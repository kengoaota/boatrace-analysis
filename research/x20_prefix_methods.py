"""Pre-decision rules for controlled pair tests. No finish, payout, date or venue input."""
from itertools import permutations
P=[''.join(t) for t in permutations('123456',2)]
NAMES=('prior','reverse','pairProb','market','value','change1','change2','model','x20','fixed','split')
def propose(core,ref,extra,pairs,axis,q,pairProb,book,book2):
    have={p[:2] for p in core}
    lost=next((t for t in ref if t[:2] not in have),None)
    original=core[0]
    # Keep the second slot when the registered K3 rule intentionally left it alone.
    adjustable=original not in extra
    prices=book or {}
    def ranking(t):
        return q[t]*prices.get(t,1.)**0.5
    def choose(pool,score,backup):
        return min(pool,key=lambda x:(-score(x),x),default=backup)
    def options(t):
        x,y,z=t
        inv=y+x+z
        pool=[p+z for p in P if z not in p and p not in have]
        # Restore30's gate guarantees that the original exists in this pool.
        assert t in pool and pool
        priced=[s for s in pool if prices.get(s,0)>=30]
        both=[s for s in (t,inv) if s in pool]
        ax=axis[0] if axis else []
        ex=axis[1] if axis else []
        def support(s):
            return sum(i in s for i in ax)-sum(i in s for i in ex)
        o=dict(prior=t,reverse=inv if inv in pool else t,
            pairProb=choose(both,lambda s:pairProb[s[:2]],t),
            market=choose(both,lambda s:1/book2[s[:2]] if book2 else 1/prices[s],t),
            value=choose(priced,ranking,t),
            change1=choose([s for s in priced if s[1]==y],lambda s:q[s],t),
            change2=choose([s for s in priced if s[0]==x],lambda s:q[s],t),
            model=choose(priced,lambda s:q[s],t),
            x20=choose([s for s in priced if s[:2] in pairs],lambda s:q[s],t),
            fixed=choose(priced,lambda s:(support(s)+4)*2+q[s],t),
            split=choose([s for s in priced if s[0]!=original[0]],lambda s:q[s],t))
        assert all(s in pool and s[-1]==z for s in o.values())
        return o
    qualified=bool(lost and prices.get(lost,0)>=30)
    add=options(lost) if qualified else {}
    tickets={}
    for name in NAMES:
        tickets['add_'+name]=core+[add[name]] if qualified else core
        tickets['sub_'+name]=[add[name]]+core[1:] if qualified and adjustable else core
        assert len(tickets['add_'+name])==len(core)+int(qualified)
        assert len(tickets['sub_'+name])==len(core)
    # A different, strictly same-third swap. Keep K3 tail and spend intact.
    for mode in ['one','two','both','dir']:
        pick=original
        if adjustable:
            x,y,z=original
            pool=[p+z for p in P if z not in p and p not in have and (
                mode=='both' or (mode=='one' and p[1]==y) or (mode=='two' and p[0]==x)
                or (mode=='dir' and p==y+x))]
            score=lambda p:pairProb[p[:2]]**.5*q[p]**.5
            pick=choose([original]+pool,score,original)
        tickets['keep3_'+mode]=[pick]+core[1:]
        assert tickets['keep3_'+mode][0][2]==original[2]
    # The availability of a book never excludes the race.
    for name,keep in dict(
        gapHead=lost and original[0]!=lost[0],
        gapSecond=lost and original[0]==lost[0],
        alternate=lost and all(s[0]!=lost[0] for s in core),
        sameThird=lost and any(s[2]==lost[2] for s in core),
        diffThird=lost and all(s[2]!=lost[2] for s in core),
        modelBacked=lost and lost[:2] in sorted(P,key=lambda s:(-pairProb[s],s))[:10],
        outside=lost and lost[:2] not in sorted(P,key=lambda s:(-pairProb[s],s))[:10],
        inAxis=lost and axis and all(i in lost for i in axis[0]),
        noOverlap=lost and axis and not any(i in lost for i in axis[1]),
        prefer30=lost and prices.get(original,0)<30,
        noBoat1=lost and '1' not in lost[:2],
        boat1=lost and '1' in lost[:2]).items():
        tickets['gate_'+name]=core+[lost] if qualified and keep else core
    for m,bet in tickets.items():
        assert len(bet)==len(set(bet)) and all(len(set(p))==3 for p in bet)
    return tickets
