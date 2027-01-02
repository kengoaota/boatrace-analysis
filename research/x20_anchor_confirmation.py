"""Frozen reference with run-in, later-period and prequential checks at fixed cost."""
from collections import Counter,defaultdict
from random import Random
import x20_anchor_conditions as ref
from x20_replay_cash import settle
from x20_boxjoin_tail import metrics

PRIOR=ref.decide
CUT='2026-12-25'
METHODS='common p15 lowEx join both04 union local motor corroborate three lane power raceShape'.split()
POOL=METHODS[3:]
def decide(pair,b,q,styles,plan):
    prev,tags=PRIOR(pair,b,q,styles,plan)
    c=prev['common']
    r=prev['join']
    out={m:prev[m] if m in METHODS[:4] else r for m in METHODS}
    if c==r:return out,tags
    old,=set(c)-set(r)
    new,=set(r)-set(c)
    a=sorted(set(old)-set(new));h=sorted(set(new)-set(old))
    x=q['x'];entry=x.get('entry') or {};ex=x.get('ex') or {}
    def advantage(table,j,amount,sign=1):
        if not all(t in table and table[t][j] is not None for t in a+h):return False
        v=sum(table[t][j] for t in a)-sum(table[t][j] for t in h)
        return sign*v>=amount*len(a)-1e-9
    local=advantage(entry,5,1)
    motor=advantage(entry,6,10)
    player=advantage(entry,4,1)
    time=advantage(ex,0,4,-1)
    course=advantage(ex,1,1,-1)
    st=advantage(entry,3,.02,-1)
    agree=prev['lowEx']==c
    either=agree or prev['lowA']==c
    # Each gate can only keep a ticket from the original common set.
    flags=dict(both04=agree,union=either,
               local=agree or (local and time),
               motor=agree or (motor and time),
               corroborate=agree or (local and motor and (player or time)),
               three=agree or sum([player,local,motor,time,st])>=3,
               lane=agree or (course and time and st),
               power=agree or (player and motor and st),
               raceShape=agree or (old[0]==pair[0]!=new[0] and course and (player or time)))
    for m,stop in flags.items():
        if stop:out[m]=c
    for m,v in out.items():
        assert len(v)==len(c)==len(set(v)) and c[:5]==v[:5]
        if m in POOL:assert v==r or v==c
    return out,tags

def compare(g,m):
    records=g[m]
    stats=metrics(records)
    days=Counter()
    recovered=lost=lost5=lost10=0
    for a,b in zip(records,g['join']):
        assert a[:3]==b[:3]
        days[a[0]]+=a[3]-b[3]
        recovered+=bool(a[4] and not b[4])
        lost+=bool(b[4] and not a[4])
        lost5+=bool(b[4]>=5000 and not a[4])
        lost10+=bool(b[4]>=10000 and not a[4])
    return stats+[recovered,lost,lost5,lost10,sum(z>0 for z in days.values()),
                  sum(z<0 for z in days.values()),sum(days.values())-max(days.values())]

def choose(g):
    # Use only completed prior dates. Require all baseline hits, nonnegative
    # relative profit and no deterioration if the best delta day is omitted.
    candidates=[]
    for m in POOL:
        s=compare(g,m)
        if s[17]==0 and s[5]>=sum(t[3]-t[2] for t in g['join']) and s[22]>=0:
            candidates.append(m)
    return max(candidates,key=lambda m:(compare(g,m)[2],compare(g,m)[22]))

def audit():
    ref.decide=decide
    frozen,answers=ref.prepare()
    assert len(frozen)==4071
    daily=defaultdict(list)
    for row in frozen:daily[row[0]].append(row)
    groups=defaultdict(lambda:defaultdict(list))
    stopped=Counter()
    chosen=Counter()
    fixed=None
    for d,rows in sorted(daily.items()):
        if d>=CUT and fixed is None:
            fixed=choose(groups['early'])
            print('LOCK',fixed,flush=True)
        pre=choose(groups['all']) if groups['all'] else 'join'
        chosen[pre]+=1
        for _,k,block,live,p,plans,why in rows:
            y=answers[d,k]
            tags=['all','early' if d<CUT else 'later','saved' if live else 'replay','jan' if d>='2027' else 'dec','V'+k[:2]]
            plans['walk']=plans[pre]
            if fixed:plans['locked']=plans[fixed]
            scores={m:settle(y,v) for m,v in plans.items()}
            for m,z in scores.items():
                if m=='locked':
                    groups['hold'][m].append(z)
                    continue
                if m in POOL and bool(z[4])!=bool(scores['join'][4]):
                    print('CHANGE',m,d,k,int(live),y['w'],y['pay'],int(z[4]>0))
                for tag in tags:
                    groups[tag][m].append(z)
                    stopped[tag,m]+=plans[m]!=plans['join']
    assert groups['hold']['locked']==groups['later'][fixed]
    del groups['hold']
    assert metrics(groups['all']['join'])[:6]==[4071,5.99,1551,38.1,83.89,-392620]
    assert metrics(groups['all']['lowEx'])[:6]==[4071,5.99,1549,38.05,83.77,-395540]
    print('DAYRULE',dict(chosen))
    for tag,g in sorted(groups.items()):
        for m in g:
            row=compare(g,m)
            print('VENUE' if tag.startswith('V') else 'TEST',tag,m,*row,stopped[tag,m])
    g=groups['all']
    for m in [*POOL,'walk']:
        dates=defaultdict(lambda:[0,0,0])
        for x,y in zip(g[m],g['join']):
            a=dates[x[0]];a[0]+=x[2];a[1]+=x[3]-y[3];a[2]+=bool(x[4])-bool(y[4])
        rng=Random(270103)
        val=list(dates.values())
        draws=[]
        for _ in range(2000):
            den,diff,hits=map(sum,zip(*rng.choices(val,k=len(val))))
            draws.append((round(diff*100/den,3),hits))
        print('BAND',m,[(sorted(v)[49],sorted(v)[1949]) for v in zip(*draws)])
    print('PASS',len(frozen),len([t for t in groups if t.startswith('V')]))
if __name__=='__main__':audit()
