from x20_cross_input import racers,slate,digest
from x20_prior_scenario import scenario
from x20_cross_runner import runner,complete
from x20_cross_trial import bytime
from collections import defaultdict,Counter
from random import Random

def run():
    locked=[]
    stats=defaultdict(Counter)
    raw=slate()
    for d,k,base,q,_,_ in raw:
        before=digest([base,q])
        s=scenario(q['f'],q['a'])
        b=runner(s,q['a'],q['dist'])
        first=next((t for t in base if t[0]==s['boat']),None)
        popular=max((t for t in sorted(q['dist']) if t[0]==s['boat']),key=q['dist'].get)
        assert before==digest([base,q])
        locked.append([s,b,first,popular])
    print('SEALED',digest(locked))
    for (d,k,base,q,_,y),(s,b,first,pop) in zip(raw,locked):
        if not racers(y) or not y['style']:continue
        p=s['boat']+b['boat']
        w=y['w']
        now=complete(s,b,w,y['style'])
        old=bool(first and first[:2]==w[:2] and s['move']==y['style'])
        joint=pop[:2]==w[:2] and s['move']==y['style']
        for tag in bytime(d)+([k[:2],d] if d<'2027' else []):
            z=stats[tag]
            z.update(n=1,old=old,now=now,joint=joint,add=now and not old,drop=old and not now,
                     pair=p==w[:2],combo=now and w in base,covered=any(t[:2]==p for t in base),
                     missing=first is None,coveredWin=now and any(t[:2]==p for t in base))
    assert stats['dec']['now']==870 and stats['jan']['now']==23
    for tag,z in sorted(stats.items()):
        if not tag.startswith('2026'):
            print('FOLLOW',tag,*(z[v] for v in 'n old joint now add drop pair combo covered missing coveredWin'.split()))
    days=[x for k,x in stats.items() if len(k)==10]
    venues=[x for k,x in stats.items() if len(k)==2]
    for field in ['old','joint']:
        for group in [days,venues]:
            delta=[v['now']-v[field] for v in group]
            print('CHANGE',field,len(delta),sum(x>0 for x in delta),sum(x<0 for x in delta),min(delta),max(delta))
        random=Random(20270101)
        def draw():
            sample=random.choices(days,k=len(days))
            return round(100*sum(v['now']-v[field] for v in sample)/sum(v['n'] for v in sample),3)
        samples=sorted(draw() for _ in range(10000))
        print('INTERVAL',field,samples[249],samples[9749])
if __name__=='__main__':run()
