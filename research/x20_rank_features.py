"""Frozen T-15 odds diagnostics. No outcome, payout or actual final rank inputs."""
from collections import Counter
from itertools import permutations
from math import isfinite

TRIPLES=frozenset(''.join(t) for t in permutations('123456',3))
PAIRS=frozenset(t[:2] for t in TRIPLES)
BANDS=((1,5),(6,10),(11,20),(21,30),(31,50),(51,120))

def ordered(book,space):
    if not book or book.keys()!=space or not all(isfinite(x) and x>=1 for x in book.values()):return []
    return sorted(book,key=lambda t:(book[t],t))

def rank_features(book,exact,paired=None):
    a=ordered(book,TRIPLES)
    if not a:return None
    b=ordered(exact,PAIRS)
    low=book[a[0]]
    heads=Counter(t[0] for t in a[:10])
    mass=sum(1/book[t] for t in a[:10])/sum(1/book[t] for t in a)
    totals=Counter()
    for t in a:totals[''.join(sorted(t))]+=1/book[t]
    groups=sorted(totals,key=lambda k:(-totals[k],k))
    signals=dict(floor=low>=15,thin=mass<=.35,wide=len(heads)>=3,
                 noDominant=max(heads.values())<=5,lowOne=heads['1']<=4,
                 both=low>=15 and mass<=.35,additional=low<15 and mass<=.35,
                 either=low>=15 or mass<=.35)
    plan={'top3':a[:3],'rank11':a[10:13],'rank21':a[20:23],'rank31':a[30:33]}
    if paired:
        assert len(set(paired))==len(paired)==3 and low>=15
        plan['paired']=list(paired)
        # Keep the first two tickets. Compare an extra ordering of those boats
        # with a new third boat after the same first and second finishers.
        keep=list(paired[:2])
        for name,fn in [('order',lambda t:sorted(t)),('third',lambda t:t[:2])]:
            prefixes=[fn(t) for t in keep]
            extra=next(t for t in a if t not in keep and fn(t) in prefixes)
            plan[name]=keep+[extra]
        plan['mid']=keep+[next(t for t in a[10:30] if t not in keep)]
        # One short-priced set, three different finishing orders.
        plan['set3']=[t for t in a if ''.join(sorted(t))==groups[0]][:3]
    for q in plan.values():assert len(q)==len(set(q))==3
    return dict(a=a,b=b,signals=signals,plans=plan,share=mass,heads=len(heads),
                cutTie=book[a[9]]==book[a[10]],low=low)

def ranks(f,w,book,exact):
    a,b=f['a'],f['b']
    order=[t for t in a if sorted(t)==sorted(w)]
    third=[t for t in a if t[:2]==w[:2]]
    x=w[:2]
    r=a.index(w)+1
    # Tie intervals give a bound on shifts in or out of the target band.
    lo=1+sum(v<book[w] for v in book.values())
    hi=sum(v<=book[w] for v in book.values())
    assert lo<=r<=hi
    return dict(rank=r,pair=b.index(x)+1 if b else None,third=third.index(w)+1,
        order=order.index(w)+1,lo=lo,hi=hi,
        pairTie=bool(b and exact[b[4]]==exact[b[5]]),headMatch=a[0][0]==w[0])
