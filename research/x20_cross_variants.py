"""Exploratory candidates decided on 30 Dec JST. Pure functions of frozen pre-race inputs."""
from itertools import permutations
def choices(q,od):
    a,u,c=q
    eligible=[]
    if od and len(od)==120:
        for i,t in enumerate(a):
            k=''.join(sorted(t))
            if k in u:continue
            order=[''.join(v) for v in permutations(k)]
            if any(not od.get(v) or od[v]<=0 for v in order):continue
            support=(1/od[t])/sum(1/od[v] for v in order)
            eligible.append((support,i,k,od[t]>min(od[v] for v in order)))
    def convert(keep):
        pool=[t for t in eligible if keep(*t)]
        if not pool:return q
        _,i,k,_=min(pool)
        return a[:i]+a[i+1:],u+[k],c
    return dict(spread=q,nonFav=convert(lambda p,i,k,b:b),fav=convert(lambda p,i,k,b:not b),
        split=convert(lambda p,i,k,b:p<1/3),uncertain=convert(lambda p,i,k,b:p<.25),
        crowded=convert(lambda p,i,k,b:p<1/3 and not b),longOrder=convert(lambda p,i,k,b:p<1/6),
        firstOnly=convert(lambda p,i,k,b:p<1/3 and i==0),lateOnly=convert(lambda p,i,k,b:p<1/3 and i>0))
def compress(b,book):
    n=len(b)
    def cut(k):return b[:max(1,n-k)]
    missing=book=='neither'
    proxy=book=='three'
    return dict(mass=b,noMarket1=cut(int(missing)),noMarket2=cut(2*missing),noMarket3=cut(3*missing),
        tier=cut(2*missing+int(proxy and n>=10)),high=cut(int(n>=10)),proxy=cut(int(proxy)),indirect=cut(int(proxy or missing)))
