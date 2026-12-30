"""Preserve rare tails and remove redundant coverage. Prospective rules receive pre-cutoff values only."""
from x20_margin_rules import alternatives
def position(b,book,p,market,pairs):
    s=alternatives(b,book,p,market)['small']
    def remove(items,count=2):
        if book!='neither':return s
        weakest=[t for t in reversed(s[1:]) if p[t]<=1/30 and t in items][:count]
        return [t for t in s if t not in weakest]
    seen=set(pairs)
    out=dict(small=s,lastTwo=remove(s),keepLast=remove(s[:-1]),keepTwo=remove(s[:-2]),
        keepX=remove([t for t in s if t not in seen]),keepFamily=remove([t for t in s if t not in seen and t[::-1] not in seen]),
        keepOuter=remove([t for t in s if t[0] not in '56']),keepInner=remove([t for t in s if t[0] in '56']),
        keepEdge=remove([t for t in s[:-1] if t not in seen and t[::-1] not in seen]))
    assert all(0<len(v)<=len(b) and len(set(v))==len(v) for v in out.values())
    return out
def rescue(votes,q):
    a,u,c=q
    def key(i):return ''.join(sorted(a[i]))
    def swap(indices,trio=False):
        for i in indices:
            rem=a[:i]+a[i+1:]
            if trio:
                if key(i) not in u:return rem,u+[key(i)],c
            elif a[i][:2] not in c:
                return rem,u,c+[a[i][:2]]
        return q
    blocked=[i for i,t in enumerate(a) if votes and set(votes)<=set(t[:2])]
    repeat=[i for i,t in enumerate(a) if any(i!=j and z[:2]==t[:2] for j,z in enumerate(a))]
    family=[i for i,t in enumerate(a) if any(i!=j and key(j)==key(i) for j in range(len(a)))]
    paidSet=[i for i,t in enumerate(a) if key(i) in u]
    paidPair=[i for i,t in enumerate(a) if t[:2] in c]
    out=dict(spread=q,blocked=swap(blocked),blockedSet=swap(blocked,True),repeat=swap(repeat),
        repeatSet=swap(repeat,True),repeatLast=swap(repeat[::-1]),family=swap(family),
        fromTrio=swap(paidSet),fromPair=swap(paidPair,True),union=swap(blocked+repeat))
    assert all(sum(map(len,t))==sum(map(len,q)) and all(len(z)==len(set(z)) for z in t) for t in out.values())
    return out
