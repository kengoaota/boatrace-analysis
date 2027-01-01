"""Paired day-by-day scoring. Inputs are locked before each day's settlements are read."""
from collections import Counter,defaultdict
from random import Random
from math import fsum
import gzip,json
from x20_scene_source import digest,encode
from x20_flow_inputs import fetch,rows,depth,DAY,settle,summary,CACHE
from x20_flow_model import Courses,Follow
from x20_flow_rules import make,NAMES
from x20_wall_model import racers
from x20_wall8_engine import dawn

def replay():
    model=Follow(Courses(fetch('history.gz')))
    batches=defaultdict(list)
    for d,k,b,q,_,y,ip in rows():batches[d].append((k,b,q,y,ip))
    pending=[]
    decisions=[]
    stamps=[]
    for d,batch in sorted(batches.items()):
        waiting=[]
        for prev,ts,frame in pending:
            if ts<dawn(d):
                assert prev<d
                model.observe(frame)
            else:waiting.append((prev,ts,frame))
        pending=waiting
        model.finish()
        locked=[]
        for k,b,q,_,ip in batch:
            if q:
                pools,fields,mix=model.predict(q,k[:2])
                picks,signals=make(b,q,ip,pools,mix)
            else:
                picks,signals,fields=dict.fromkeys(NAMES,b),{},[]
            locked.append((k,picks,signals,fields))
        stamps.append((d,model.fits[0].n,digest([z[:3] for z in locked])))
        for (k,b,q,y,ip),(name,plans,u,fields) in zip(batch,locked):
            assert name==k and plans['base']==b
            if not y.get('w'):continue
            if q and racers(y) and y.get('known'):
                w=y['w']
                train=[(fields[j-1][w[:j]],w[j]) for j in (1,2)]
                pending.append((d,y['known'],train))
            decisions.append([d,k,ip,plans,u,y])
        if d.endswith(('09','18','24','31','01')):print('STAMP',*stamps[-1],flush=True)
    print('FROZEN',digest(stamps),len(decisions),flush=True)
    return decisions


def pair(rs,orig):
    improved=lost=0
    daily,venues=Counter(),Counter()
    for r,b in zip(rs,orig):
        assert r[:3]==b[:3] and r[2]==800
        improved+=r[4]>0 and b[4]==0
        lost+=r[4]==0 and b[4]>0
        for dest,key in [(daily,r[0]),(venues,r[1])]:dest[key]+=r[3]-b[3]
    result=[improved,lost]
    for vals in (daily,venues):
        result.extend([sum(z>0 for z in vals.values()),sum(z<0 for z in vals.values()),sum(vals.values())-max(vals.values())])
    return result


def report(decisions):
    bags=defaultdict(lambda:defaultdict(list))
    diff=Counter()
    trials=defaultdict(Counter)
    for d,k,ip,plans,u,y in decisions:
        e=dict(y,day=d,v=k[:2])
        jan=d==DAY
        part='jan' if jan else 'dec'
        groups=[part]
        if not jan:
            groups+=['early' if d<'2026-12-19' else 'mid' if d<'2026-12-25' else 'late','v'+k[:2]]
        if ip is not None:
            groups.append(part+('Weak' if ip<.4 else 'Mod' if ip<.6 else 'Strong'))
        if u:
            if u['hot']:groups.append(part+'Hot')
            if u['off']:groups.append(part+'Risk')
            groups.append(part+'_'+u['mode'])
        if y['w'][0]!='1' and y.get('style')=='まくり':groups.append(part+'Sweep')
        if '1' not in y['w']:groups.append(part+'Out')
        for key,bets in plans.items():
            r=settle(e,bets)
            for g in groups:
                bags[g][key].append(r)
                diff[g,key]+=bets!=plans['base']
        if u and racers(y) and y.get('style'):
            w=y['w']
            for group in groups:
                c=trials[group]
                c.update(n=1,hot=u['hot'],off=u['off'])
                for j,t in enumerate(u['mains']):
                    c['main'+str(j)]+=t==w[:2] and u['style']==y['style']
                for j in (0,1):
                    c['second'+str(j)]+=u['second'][w[0]][j]==w[1]
                    c['third'+str(j)]+=u['third'][w[:2]][j]==w[2]
    assert len(bags['dec']['base'])==3755 and len(bags['jan']['base'])==143
    for g in ['dec','early','mid','late','jan','decWeak','janWeak','decHot','decRisk','decSweep','decOut','janSweep']:
        c=trials[g]
        print('READ',g,c['n'],*(c['main'+str(j)] for j in range(5)),*(c[i+str(j)] for i in ['second','third'] for j in (0,1)))
        for key in NAMES:
            rs=bags[g][key]
            values=summary(rs)
            print('CASH',g,key,diff[g,key],values[0],values[1],values[2],values[5],values[6],values[7],
                  sum(z[3]>z[2] for z in rs),*pair(rs,bags[g]['base']))
    for g in sorted(bags):
        if g.startswith('v') or g.startswith('dec_'):
            print('GROUP',g,len(bags[g]['base']),*[summary(bags[g][key])[5] for key in NAMES])
    for key in NAMES[1:]:
        delta=defaultdict(lambda:[0,0,0])
        for a,b in zip(bags['dec'][key],bags['dec']['base']):
            n=delta[a[0]]
            n[0]+=a[3]-b[3]
            n[1]+=(a[4]>0)-(b[4]>0)
            n[2]+=1
        rng=Random(20270102)
        vals=list(delta.values())
        changes=[]
        for _ in range(5000):
            pay,hit,n=map(sum,zip(*rng.choices(vals,k=len(vals))))
            changes.append((pay/(8*n),100*hit/n))
        print('CI',key,*(round(sorted(z)[j],3) for z in zip(*changes) for j in (125,4874)))

if __name__=='__main__':
    report(replay())
