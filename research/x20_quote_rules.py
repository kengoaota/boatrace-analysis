"""Ticket rules with no outcome arguments, for the Dec 30 quote-gap study."""
from collections import Counter
from x20_shadow_direction import clean,P2,P3
from x20_margin_rules import alternatives
def quotes(obs):
    two=clean(obs.get('od2'),P2);three=clean(obs.get('od3'),P3)
    # Price implied by all four possible thirds, for each ordered pair.
    implied=Counter()
    if three:
        for q in sorted(three):implied[q[:2]]+=1/three[q]
    return two,three,dict(implied)
def pair(obs,book,b,prob,market):
    t,o,implied=quotes(obs)
    old=alternatives(b,book,prob,market)['small']
    out=dict(mass=b,small=old)
    n=len(old)
    # A single cut on a marginal low probability pair. Compare exchange at fixed cost.
    base=sum(prob[k] for k in old)
    both=bool(t and implied)
    cheap=[k for k in old if both and t[k]*implied[k]<.8]
    eligible=[k for k in cheap if prob[k]<=1/30]
    def cut(g):
        return [k for k in old if k!=min(g,key=lambda k:(prob[k],k))] if g and n>1 else old
    out['discount']=cut(eligible)
    out['tail']=cut([k for k in old if prob[k]<=1/30]) if t else old
    out['valueCut']=cut([k for k in old if t and prob[k]<=1/30 and prob[k]*t[k]<.75])
    # Rescue a single outsider only when the mass floor is retained.
    options=[k for k in prob if k not in old and base-prob[old[-1]]+prob[k]>=.80]
    for label,valid,metric in [('premium',both,lambda k:implied[k]*t[k]),
                               ('value',t,lambda k:prob[k]*t[k]),
                               ('avoid',both,lambda k:1/(implied[k]*t[k]))]:
        x=old
        if options and valid:
            h=max(options,key=lambda k:(metric(k),prob[k],k))
            if metric(h)>=1.25*metric(old[-1]):x=old[:-1]+[h]
        out[label]=x
    assert all(0<len(v)<=len(b) and len(set(v))==len(v) for v in out.values())
    return out
def mixed(obs,q):
    t,o,implied=quotes(obs)
    a,u,c=q
    def change(indices):
        if not indices:return q
        i=indices[0];k=a[i][:2]
        if k in c:return q
        return a[:i]+a[i+1:],u,c+[k]
    # The exchange converts exactly one trifecta into its own ordered pair.
    active=[i for i,s in enumerate(a) if s[:2] not in c]
    cross=sorted([i for i in active if t and o],key=lambda i:-t[a[i][:2]]*implied[a[i][:2]])
    high=[i for i in cross if t[a[i][:2]]*implied[a[i][:2]]>=1.25]
    low=[i for i in cross if t[a[i][:2]]*implied[a[i][:2]]<=.8]
    weak=[i for i in active if o and 1/o[a[i]]/implied[a[i][:2]]<.25]
    least=[i for i in active if obs.get('t') and a[i][-1] not in obs['t']]
    repeat=[i for i in active if any(i!=j and a[i][:2]==s[:2] for j,s in enumerate(a))]
    # Independent third-candidate controls.
    f=obs.get('t') or []
    top=[i for i in active if f and a[i][-1]==f[0]]
    out=dict(spread=q,premium=change(high),discount=change(low),weak=change(weak),
        highWeak=change([i for i in high if i in weak]),noVote=change(least),
        vote=change(top),double=change(repeat),first=change([i for i in active if len(a)>1 and i==0]),
        single=change([i for i in active if len(a)==1 and not u and not c]),
        disagree=change([i for i in least if i in weak]))
    assert all(sum(map(len,v))==sum(map(len,q)) and len(set(v[2]))==len(v[2]) for v in out.values())
    return out
