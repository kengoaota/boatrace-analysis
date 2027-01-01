"""Historical paired forward replay. Do not fit on restored features in this comparison."""
import json,subprocess,gzip
from datetime import datetime
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from x20_wall8_engine import Engine,dawn
from x20_scene_source import digest,encode,read,FIRST,LAST
from x20_turn_input import inputs,capture,outcome
from x20_card_restore import restore
from x20_wall_model import racers
from x20_attack_stream import observe
from x20_attack_one import rank_attack
from x20_replay_cash import settle,summary

def fetch():
    folder=Path("rosters")
    def git(*args):
        return subprocess.check_output(["git","-C",str(folder),*args],text=True)
    git('fetch','--no-tags','-q','--filter=blob:none','--shallow-since=2026-12-07T00:00:00+09:00','origin','boatrace-live')
    paths=['live/'+date+'/'+sub for date in ('2026-12-*','2027-01-01') for sub in ('morning_entries/','recovery_entries/','schedule.json')]
    paths+=['live/2027-01-01/'+p for p in ('results/','timed/*/*-15.json','exhibition_live/')]
    git('sparse-checkout','set','--no-cone',*['/'+p for p in paths])
    stamps={}
    for line in git('log','--first-parent','--format=@%ct','--name-only','--no-renames','--','live/2026-12-*/*entries/*.json','live/2027-01-01/').splitlines():
        if line.startswith('@'):stamp=int(line[1:])
        elif line:stamps.setdefault(line,stamp)
    print('SOURCE',git('rev-parse','HEAD').strip(),len(stamps),flush=True)
    return folder,stamps

def forecast(e,d,k,x):
    card,train,f,dist=observe(e,d,k,x)
    attack,plain=rank_attack(f,dist,e.past,k[:2])
    return dict(p=card['p'],a=attack,line=card['line'],ip=card['insideProb'],dist=dist,raw=plain,
                weather=x.get('weather'),card=card['card'],ex=card['ex'],book=card['book']),train

def shrink(p):
    return {k:v for k,v in p.items() if k!='dist'}

def replay():
    c=Counter()
    rows=[]
    data=inputs()
    root,stamps=fetch()
    e=Engine()
    pending=[]
    def compare(d,k,x,y,sched,live=None):
        if not sched.get('deadline_jst'):return
        cut=datetime.fromisoformat(d+'T'+sched['deadline_jst']+':00+09:00')
        if x.get('missing'):
            extra=restore(x,d,k,cut,sched,stamps,root)
            c['input_missing']+=1
            if extra.get('entry'):c['card_only']+=1
            return
        orig,train=forecast(e,d,k,x)
        if live is not None:assert orig['p']==live['p']
        if cut.timestamp()!=x['cut']:
            c['different_cut']+=1
            new=x
        else:new=restore(x,d,k,cut,sched,stamps,root)
        info=new.get('cardSource',{})
        if info:
            assert not x.get('entry') and new['at']==x['at'] and new['entry']
            assert all(0<max(v)<=new['at'] for v in new['provenance'].values())
            q=forecast(e,d,k,new)[0]
        else:q=orig
        if d<=LAST:
            c['early_count']+=1
            if y.get('w'):
                c['n']+=1
                c['hit']+=int(y['w'] in orig['p'])
        rows.append([d,k,shrink(orig),q,info,y])
        return train
    for d,day in sorted(data.items()):
        e.day=d
        skip=[]
        for when,k,y,t in pending:
            if y['known']<dawn(d):e.fit(when,k,y,t)
            else:skip.append((when,k,y,t))
        pending=skip
        e.finish()
        schedule=read(root/'live'/d/'schedule.json').get('races',{})
        for k,(x,y) in sorted(day.items()):
            t=None
            if d>=FIRST:
                if k not in schedule or not schedule[k].get('deadline_jst'):
                    if 'cut' in x:
                        r={'deadline_jst':datetime.fromtimestamp(x['cut']+32400,datetime.fromisoformat('2000-01-01T00:00:00+00:00').tzinfo).strftime('%H:%M')}
                    else:continue
                else:r=schedule[k]
                t=compare(d,k,x,y,r)
            if racers(y) and y.get('known'):pending.append((d,k,y,t))
        if d>=FIRST:print('DAY',d,len(rows),flush=True)
    print('REPLAY',dict(c),flush=True)
    assert (c['early_count'],c['n'],c['hit'])==(3556,3540,1678)
    d='2027-01-01'
    import x20_scene_source,x20_turn_input
    x20_scene_source.LIVE=x20_turn_input.LIVE=root
    state=Path('published/wall8-state/current.json.gz')
    e=Engine.read(state)
    w=read(Path('published')/d/'wall8.json')
    assert e.day==d and sha256(state.read_bytes()).hexdigest()==w['model']
    sch=read(root/'live'/d/'schedule.json')['races']
    for k,z in w['races'].items():
        if k in w['cancelled'] or z.get('route'):continue
        r=sch[k]
        cut=datetime.fromisoformat(d+'T'+r['deadline_jst']+':00+09:00')
        x=capture(d,k,cut,sch,stamps)
        if digest(x)!=z['hash']:
            c['hash_diff']+=1
            continue
        y=outcome(d,k,cut,stamps) if z.get('result') else {}
        compare(d,k,x,y,r,z)
    print('TOTAL',dict(c),len(rows),flush=True)
    return rows

def swaps(q):
    old=q['p']
    a=q['a']
    winner=a['boat']
    inside=q['line'][0]
    price=q['dist']
    out={'restored':old}
    def add(label,pred,condition):
        t=max((t for t in sorted(price) if pred(t)),key=price.get)
        out[label]=old[:-1]+[t] if condition and t not in old else old
    only=all(t[0]==inside for t in old)
    add('outside',lambda t:t[0]==winner,only)
    add('pair',lambda t:t.startswith(winner+a['follow']),only)
    add('guard',lambda t:t.startswith(winner+a['follow']),a['prob']>=.10 and q['ip']<.65)
    add('reverse',lambda t:t[:2]==old[0][1::-1],a['prob']>=.10 and q['ip']<.65)
    add('runner',lambda t:t==old[0][0]+old[0][2]+old[0][1],q['ip']>=.5)
    return out

def analyze(rows,name):
    c=Counter()
    bags=defaultdict(list)
    for d,k,p,q,info,y in rows:
        c['count']+=1
        c['missing']+=int(not p['card'])
        c['fixed']+=bool(info)
        if info:
            c['revised']+=info['revised']
            c['st']+=bool(info['st'])
        if not y.get('w'):continue
        if racers(y) and y.get('style'):
            for h,v in [('old',p),('new',q)]:
                c[h+'A']+=int(v['a']['boat']==y['w'][0] and v['a']['move']==y['style'])
                c[h+'B']+=(v['ip']-int(v['line'][0]==y['w'][0]))**2
        for h,group in dict(old=p['p'],**swaps(q)).items():
            assert len(set(group))==len(group)==8
            bags[h].append(settle(dict(y,day=d,v=k[:2]),group))
    print('CARDS',name,dict(c))
    for h,b in bags.items():
        if name in ('dec','last','jan','early') or h in ('old','restored'):
            print('SCORE',name,h,summary(b))
if __name__=='__main__':
    path=Path('replay-store/pair.json.gz')
    if not path.exists():
        rows=replay()
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(gzip.compress(encode(rows),compresslevel=3,mtime=0))
    else:rows=json.loads(gzip.decompress(path.read_bytes()))
    dec=[r for r in rows if r[0]<'2027-01-01']
    analyze(dec,'dec')
    analyze([r for r in dec if r[0]<'2026-12-25'],'early')
    analyze([r for r in dec if r[0]>='2026-12-25'],'last')
    analyze([r for r in dec if r[4] and r[4]['st']],'st')
    analyze([r for r in dec if r[4] and not r[4]['st']],'time')
    analyze([r for r in rows if r[0]=='2027-01-01'],'jan')
