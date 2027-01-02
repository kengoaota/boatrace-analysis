"""Frozen Jan 2 holdout. Forecast code comes from pre-holdout commits only."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
from collections import Counter,defaultdict
from x20_box_input import src, turn, JST, predict, Engine, restore, scenario, runner, ROOT, D2
import x20_boxjoin as box
from x20_boxjoin_eval import select
from x20_boxjoin_tail import propose, metrics
from x20_flow_inputs import training,fetch
from x20_flow_model import Courses
from x20_replay_cash import settle
import subprocess,re
PIN='375d23460d3d3fcd1a1992d194d6953461e52824'
box.PIN='ca8fea1d757f00c5f658266bc418a547c48f45fd'
LOCK=datetime.fromisoformat('2027-01-02T16:16:04+09:00').timestamp()
OLD=datetime.fromisoformat('2027-01-02T15:16:04+09:00').timestamp()
METHODS=('common','long_guard','equal_two','eight','full','core','add_split')
EXPERIMENTS=('only_mid','only_big','only_low','outside_one')
def one_slot(picks,odds,pair,z):
    # Keep at least five original tickets; fewer than six means unchanged.
    common=picks['common']
    for m in EXPERIMENTS:picks[m]=list(common)
    if len(common)<6 or not all(odds.values()):return
    candidates=[t for t in picks['equal_two'] if t not in common]
    for m in EXPERIMENTS:
        if m=='outside_one':
            extra=sorted((t for t in z if t[0] not in pair and t not in common and odds[t]>=50),
                         key=lambda t:(-z[t][0]*z[t][2]*z[t][3],t))
        else:
            extra=[t for t in candidates if (odds[t]<100)==(m=='only_mid')]
        limit=len(common) if m=='only_low' else 50
        replaceable=[t for t in common[5:] if odds[t]<50]
        if m=='only_low':replaceable=[t for t in common if odds[t]<=limit]
        if extra and replaceable:
            picks[m].remove(replaceable[-1])
            picks[m].append(extra[0])
        assert len(picks[m])==len(set(picks[m]))==len(common)
        assert len(set(picks[m])&set(common))>=5

def original():
    if not (Path('pair-data/ledger.gz').exists() and Path('joined/locked.gz').exists()):
        print('CACHE_ABSENT');return
    raw=box.read()
    locked=box.features()
    assert src.digest(raw)=='689ed2904bc4ca8d1f793f6730b832a7aa000faccb9b918d841cb58da5452111'
    assert src.digest(locked)=='898baee01c36f0c98a7281870b1f7bdd60c861c7c4a0d50770316e99c31ed759'
    data={(e['d'],e['k']):e for e in raw}
    tickets={}
    for d,k,z,g,*_ in locked:
        e=data[d,k]
        picks,odds=propose(select,e['pair'],e['b'],e['old'],e['x'],z,g,e['alert'])
        one_slot(picks,odds,e['pair'],z)
        tickets[d,k]=picks
    assert len(tickets)==4001
    print('ARCHIVE_LOCK',src.digest([[d,k,p] for (d,k),p in tickets.items()]))
    result=defaultdict(lambda:defaultdict(list))
    for (d,k),picks in tickets.items():
        e=data[d,k]
        y=dict(e['y'],day=d,v=k[:2])
        for m in ('common','equal_two')+EXPERIMENTS:
            r=settle(y,picks[m])
            for tag in ('original','saved' if e['live'] else 'reconstructed','jan' if d>='2027' else 'dec'):
                result[tag][m].append(r)
    assert metrics(result['original']['equal_two'])[5]==-448490
    for tag,rows in result.items():
        for m,rs in rows.items():
            print('ARCHIVE',tag,m,*metrics(rs))
            if tag=='original':
                dif=Counter()
                for a,b in zip(rs,rows['common']):dif[a[0]]+=a[3]-b[3]
                print('DAILY',m,sum(v>0 for v in dif.values()),sum(v<0 for v in dif.values()),sum(dif.values())-max(dif.values()),
                      len(set(r[0] for r in rs if r[4]>=10000)))

METHODS+=EXPERIMENTS
def prior_times():
    def git(*a):return subprocess.check_output(['git','-C','old-third',*a],text=True)
    assert git('rev-parse','HEAD').strip()==box.PIN
    git('fetch','--no-tags','--filter=blob:none','--shallow-since=2026-12-31T00:00:00Z','origin',box.PIN)
    path=D2+'/predictions/*/*/G_independent_positions.json'
    git('sparse-checkout','set','--no-cone','/'+path)
    times={}
    for s in git('log','--first-parent','--no-renames','--format=@%ct','--name-only','--',path).splitlines():
        if s.startswith('@'):at=int(s[1:])
        elif s:times.setdefault(s,at)
    return times

def lock_inputs():
    old=src.read(Path('reference')/D2/'wall8.json')
    done={k for k,z in old['races'].items() if z.get('result') and k not in old['cancelled']}
    live=src.read(ROOT/D2/'wall8.json')
    xs=src.read(ROOT/D2/'x20.json')['races']
    state=ROOT/'wall8-state/current.json.gz'
    engine=Engine.read(state)
    assert engine.day==D2 and sha256(state.read_bytes()).hexdigest()==live['model']
    current={k for k,z in live['races'].items() if z.get('result') and k not in live['cancelled']}
    print('COVER',len(done),len(current),len(done-current),len(current-done),live['total']['saved'],len(live['cancelled']),flush=True)
    assert done<=current
    if not Path('flow-inputs/history.gz').exists():training()
    courses=Courses(fetch('history.gz'))
    times=prior_times()
    root=src.LIVE=turn.LIVE=Path('today')
    stamps=src.snapshot(root,PIN,[D2])
    sch=src.read(root/'live'/D2/'schedule.json')['races']
    print('SCHEDULE',len(sch),'notGraded',len(set(sch)-current-set(live['cancelled'])))
    out={};stats=Counter();fail={}
    for k in sorted(current-done):
        z=live['races'][k]
        if not (z.get('scenario') and z.get('mainRunner')):fail[k]='no_pair';continue
        if not (z['live'] and z['cut']-60*z['m']<=z['at']<z['cut']-120):fail[k]='timestamp';continue
        if z.get('route'):fail[k]='route';continue
        cut=datetime.fromtimestamp(z['cut'],JST)
        x=turn.capture(D2,k,cut,sch,stamps)
        if x.get('missing') and z.get('cardSource',{}).get('scope')=='card-only':
            x=restore(x,D2,k,cut,sch[k],stamps,root)
        if src.digest(x)!=z['hash']:fail[k]='input_hash';continue
        v=restore(x,D2,k,cut,sch[k],stamps,root) if z.get('readingHash') else x
        if v is not x and src.digest(v)!=z['readingHash']:fail[k]='reading_hash';continue
        q,_=predict(engine,D2,k,v)
        if not z.get('readingHash'):assert q['p']==z['p']
        plan=scenario(q['f'],q['a'])
        pair=plan['boat']+runner(plan,q['a'],q['dist'])['boat']
        assert pair==z['scenario']['boat']+z['mainRunner']['boat']
        b=z['p']
        old2=next((t[1] for t in b if t[0]==pair[0]),None)
        row=xs.get(k,{})
        extra={}
        if row.get('cut')==z['cut']:
            for label in ('X20','pairs','K3','third'):
                r=row.get('methods',{}).get(label,{})
                if r.get('live') and 0<r.get('at',0)<z['cut']-120 and r.get('p'):
                    if label in ('X20','pairs') and not all(re.fullmatch('[1-6]{2}',t) and t[0]!=t[1] for t in r['p']):continue
                    extra[label]=r['p']
        g,why=box.oldpick(D2,k,z['cut'],times)
        weights,_=box.traits(q,k[:2],pair,courses)
        picks,odds=propose(select,pair,b,old2,extra,weights,g,q['a']['boat']+q['a']['follow'])
        assert len(picks['common'])==len(picks['equal_two'])
        one_slot(picks,odds,pair,weights)
        stats.update(odds=int(all(odds.values())),prior=int(bool(g)),third=int('third' in extra),post=int(z['at']>LOCK))
        out[k]={m:picks[m] for m in METHODS}
        out[k]['prices']=odds
    assert len(out)+len(fail)==len(current-done)
    print('FROZEN',len(out),src.digest(out),dict(stats),fail,flush=True)
    return out,live,stamps

def evaluate():
    out,live,stamps=lock_inputs()
    results=defaultdict(lambda:defaultdict(list))
    evidence=Counter()
    for k,picks in out.items():
        z=live['races'][k]
        y=src.outcome(D2,k,datetime.fromtimestamp(z['cut'],JST),stamps)
        if not y.get('w'):print('UNVERIFIED',k,y.get('missing'));continue
        assert y['w']==z['win']
        y=dict(y,day=D2,v=k[:2])
        odds=picks.pop('prices')
        scores={m:settle(y,v) for m,v in picks.items()}
        r=scores['eight']
        assert z['result']==[int(r[4]>0),r[2],r[3]]
        tags=['new','venue'+k[:2]]
        if z['cut']>OLD:tags+=['laterCut']
        if z['at']>LOCK:tags+=['post']
        else:tags+=['before']
        if y['pay']>=5000 and y['w'] in odds:print('PRICE',k,y['w'],odds[y['w']],y['pay'])
        if y['pay']>=5000:
            print('HIGH',k,y['w'],y['pay'],[m for m,v in scores.items() if v[4]],z['at']>LOCK)
        for tag in tags:
            for m,r in scores.items():
                results[tag][m].append(r)
                if set(picks[m])!=set(picks['common']):evidence[tag,m]+=1
        if any(bool(scores[m][4])!=bool(scores['common'][4]) for m in ('equal_two','long_guard')):
            print('CHANGE',k,y['w'],y['pay'],[m for m,v in scores.items() if v[4]],z['at']>LOCK)
    print('METRICS n avg hits hit roi net positive ge3 ge5 ge10 minus1 minus3 cost paid refunds highDays changed')
    for tag,d in sorted(results.items()):
        for m,rs in d.items():
            if tag.startswith('venue') and m not in METHODS[:3]:continue
            print('TEST',tag,m,*metrics(rs),evidence[tag,m])
    print('PASS',len(results['new']['common']),len(out))
if __name__=='__main__':
    evaluate()
    original()
