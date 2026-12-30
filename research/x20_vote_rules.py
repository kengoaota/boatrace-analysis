"""Frozen controls for order uncertainty and sparse exacta inputs; no settlement parameters."""
from x20_quote_rules import quotes
from x20_margin_rules import alternatives

def exact(b,book,p,market):
    s=alternatives(b,book,p,market)['small']
    out=dict(small=s)
    def capped(v,pmax,limit):
        q=v[:]
        while len(q)>1 and len(v)-len(q)<limit and p[q[-1]]<=pmax:q.pop()
        return q
    missing=book=='neither'
    out['sparse']=capped(s,1/30,1) if missing else s
    out['sparse2']=capped(s,1/30,2) if missing else s
    out['sparse3']=capped(s,1/30,3) if missing else s
    out['indirect']=capped(b,1/30,2) if book!='two' else b
    out['sparseTight']=capped(s,1/60,3) if missing else s
    out['any']=capped(b,1/30,1)
    assert all(v and v==b[:len(v)] for v in out.values())
    return out

def third(obs,q):
    a,u,c=q
    _,book,m=quotes(obs);votes=obs.get('t') or []
    bad=[i for i,t in enumerate(a) if votes and t[-1] not in votes and t[:2] not in c]
    rejected=(obs.get('ax') or [[],[]])[1]
    def choose(g,unordered=False):
        for i in g:
            k=''.join(sorted(a[i]))
            if unordered and k in u:continue
            rest=a[:i]+a[i+1:]
            return (rest,u+[k],c) if unordered else (rest,u,c+[a[i][:2]])
        return q
    def share(i):
        return (1/book[a[i]])/m[a[i][:2]]
    popular=[i for i in bad if book and share(i)>=1/3]
    vfree=[i for i in bad if any(v not in a[i][:2] for v in votes)]
    def isSame(i):
        return any(j!=i and a[j][:2]==a[i][:2] for j in range(len(a)))
    out=dict(spread=q,unvoted=choose(bad),thirdSet=choose(bad,True),
        viable=choose(vfree),impossible=choose([i for i in bad if i not in vfree]),
        popular=choose(popular),popularSet=choose(popular,True),
        hard=choose([i for i in bad if book and share(i)>=.5]),
        rejected=choose([i for i in bad if a[i][-1] in rejected]),
        noOdds=choose([i for i in bad if not book]),
        multi=choose([i for i in bad if len(a)>1]),
        votedDuplicate=choose([i for i in range(len(a)) if isSame(i) and a[i][:2] not in c]))
    assert all(sum(map(len,t))==sum(map(len,q)) for t in out.values())
    return out
