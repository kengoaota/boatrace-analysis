"""Independent payout-band hypotheses. This module never receives a result.
Ranks use T-15 books audited at the saved T-8 decision (T-5 only on fallback).
"""
from collections import Counter
from x20_rank_features import TRIPLES,PAIRS,ordered
from x20_rank_watch import market

NAMES=('base','third','order','outside','cross','switch','extra')
def frame(book,exact,pairs,third):
    a=ordered(book,TRIPLES)
    if not a:return None
    b=ordered(exact,PAIRS)
    m=Counter();u=Counter();within=Counter();place={}
    for t in a:
        m[t[:2]]+=1/book[t]
        u[''.join(sorted(t))]+=1/book[t]
        within[t[:2]]+=1
        place[t]=within[t[:2]]
    allmass=sum(m.values())
    marginal=sorted(m,key=lambda p:(-m[p],p))
    ix={p:i for i,p in enumerate(b or marginal,1)}
    share=[sum(1/book[t] for t in a if l<=book[t]<h)/allmass
           for l,h in ((1,30),(30,100),(100,float('inf')))]
    assert abs(sum(share)-1)<1e-8
    # Ratio of inverse-odds shares, not a forecast of the final payout.
    frac=share[2]/(share[1]+share[2]) if share[1]+share[2] else 0
    signal=market(book)
    return dict(a=a,ix=ix,m=m,place=place,has2=bool(b),quote=book,exact=exact if b else {},
                setMass=u,x=set(pairs or []),t=set(third or []),signal=signal,
                share=share,frac=frac,side='outside' if frac>=1/3 else 'third')

def proposals(q,f):
    assert 1<=len(q)<=3 and len(set(q))==len(q) and set(q)<=TRIPLES
    frozen={name:list(q) for name in NAMES}
    if not f or not f['x'] or not f['t']:return frozen
    alert=f['signal']['floor']
    if not (alert or f['signal']['extra']):return frozen
    if alert:assert len(q)==3
    # One exchange at most. Keep tickets 2 and 3 when present.
    keep=q[1:]
    price=f['quote'];a=[t for t in f['a'] if t not in keep]
    mid=[t for t in a if 30<=price[t]<100]
    far=[t for t in a if price[t]>=100]
    seen={''.join(sorted(t)) for t in q}
    starts={t[:2] for t in keep}
    def choice(pool,key):
        return [min(pool,key=lambda t:(key(t),price[t],t))]+keep if pool else list(q)
    def support(t):
        return int(t[:2] in f['x'] or t[1]+t[0] in f['x'])+int(t[2] in f['t'])
    middle=choice([t for t in mid if f['ix'][t[:2]]<=5 and f['place'][t]>1],
                  lambda t:(t[2] not in f['t'],-support(t)))
    perm=choice([t for t in mid if t not in q and ''.join(sorted(t)) in seen],
                lambda t:(-support(t),-f['setMass'][''.join(sorted(t))]))
    long=choice([t for t in far if f['ix'][t[:2]]>5 and t[:2] not in starts],
                lambda t:(-support(t),f['ix'][t[:2]]))
    switch=long if f['side']=='outside' else middle
    if alert:
        frozen.update(third=middle,order=perm,outside=long,switch=switch)
        # Cross-market control: require a stronger pair rank in exacta than
        # in aggregated trifecta prices. No synthetic exacta price on gaps.
        if f['has2']:
            ranks={p:i for i,p in enumerate(sorted(f['m'],key=lambda p:(-f['m'][p],p)),1)}
            pool=[t for t in mid+far if f['ix'][t[:2]]<ranks[t[:2]] and support(t)>0]
            frozen['cross']=choice(pool,lambda t:(-support(t),f['ix'][t[:2]]/ranks[t[:2]]))
    else:
        # Evaluate additional warnings separately. No stake or alert expansion.
        frozen['extra']=switch
    for plan in frozen.values():
        assert len(q)==len(plan)==len(set(plan)) and list(plan[1:])==list(q[1:])
    return frozen
