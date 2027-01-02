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
        stats.update(odds=int(all(odds.values())),prior=int(bool(g)),third=int('third' in extra),post=int(z['at']>LOCK))
        out[k]={m:picks[m] for m in METHODS}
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
        scores={m:settle(y,v) for m,v in picks.items()}
        r=scores['eight']
        assert z['result']==[int(r[4]>0),r[2],r[3]]
        tags=['new','venue'+k[:2]]
        if z['cut']>OLD:tags+=['laterCut']
        if z['at']>LOCK:tags+=['post']
        else:tags+=['before']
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
if __name__=='__main__':evaluate()
