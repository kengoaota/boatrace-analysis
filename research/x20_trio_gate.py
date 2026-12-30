"""Exploratory matched-arm diagnostic, prospective from 31 Dec 2026 only.
Inputs are existing podium plans and the identical predecision T-15 book.
No changes to any frozen plan, daily grade, main ledger, or review decision.
"""
from hashlib import sha256
import json
from collections import Counter
from x20_replay_cash import basket,settle,summary

START='2026-12-31'
CURRENT='third_place_marginal_fallback'

def choose(plans,prices):
    ts=plans['paired'][0]
    # All 3 ordered tickets are available before settlement. Only exchange the first.
    assert len(ts)==3 and len(set(ts))==3 and plans['fit0'][0]==ts[1:]
    overlap=len({''.join(sorted(t)) for t in ts})<3
    long=prices[ts[0]]>=30
    return ('fit0' if overlap or long else 'paired'),long,overlap

def score(rows):
    out=dict(n=len(rows),alerts=sum(bool(p) for e,p,a in rows))
    kept=[(e,p,a) for e,p,a in rows if not p or a!='fit0' or e.get('trio') is not None]
    out['missing']=len(rows)-len(kept)
    out['swapped']=sum(a=='fit0' for e,p,a in kept)
    def calc(e,p,a):
        if not p:return settle(e,e['protect'])
        return basket(e,*p[a])
    def stats(cash):
        s=summary(cash)
        paid=sorted((t[4] for t in cash),reverse=True)
        return s+[round(100*(s[4]-sum(paid[:10]))/s[3],2) if s[3] else None]
    ref=[settle(e,e['ref']) for e,p,a in kept]
    base=[calc(e,p,'paired') for e,p,a in kept]
    new=[calc(e,p,a) for e,p,a in kept]
    assert all(x[2]==y[2] for x,y in zip(base,new))
    out.update(ref=stats(ref),paired=stats(base),gate=stats(new),
        alertGate=stats([x for x,(_,p,_) in zip(new,kept) if p]),
        switchedGate=stats([x for x,(_,p,a) in zip(new,kept) if a=='fit0']),
        switchedPaired=stats([x for x,(_,p,a) in zip(base,kept) if a=='fit0']))
    for name,prior in [('vsPaired',base),('vsRef',ref)]:
        dd=Counter();dv=Counter();change=[]
        gained=lost=0
        for x,y in zip(new,prior):
            diff=x[3]-x[2]-y[3]+y[2]
            change.append(diff);dd[x[0]]+=diff;dv[x[1]]+=diff
            gained+=int(x[4]>0 and not y[4]);lost+=int(y[4]>0 and not x[4])
        total=sum(change)
        out[name]=[gained,lost,total,total-max([0]+change),total-max([0,*dd.values()]),
                   total-max([0,*dv.values()]),total-sum(sorted([x for x in change if x>0],reverse=True)[:10])]
    return out

def report(rows,sources,emit):
    byday={}
    for e,p in rows:
        d=e['day']
        if d<START:continue
        a='paired'
        if p:
            obs=sources[d,e['k']]['windows'][str(e['minute'])]
            assert e['minute'] in (8,5) and obs['decision']==e['decision']
            a=choose(p,obs['od3'])[0]
        byday.setdefault(d,[]).append((e,p,a))
    allrows=[]
    for day,g in sorted(byday.items()):
        raw=sorted([[e['k'],e['minute'],a,p[a] if p else (e['protect'],[])] for e,p,a in g])
        emit('trioGateHash_'+day,sha256(json.dumps(raw,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        emit('trioGate_'+day,score(g));allrows.extend(g)
    if allrows:
        emit('trioGate_since_20261231',score(allrows))
        emit('trioGate_current_since_20261231',score([x for x in allrows if x[0]['source']==CURRENT]))
        for name,sub in [('all',allrows),('current',[x for x in allrows if x[0]['source']==CURRENT])]:
            if len({e['day'] for e,p,a in sub})>=14 and len(sub)>=1000:
                emit('trioGateRobust_'+name,robust(sub))

        from x20_stability_watch import spread_forward
        spread_forward(allrows,emit)
        from x20_rescue_watch import forward as rescue_forward
        rescue_forward(allrows,sources,emit)
        from x20_alert_audit import forward as audit_alerts
        audit_alerts(allrows,sources,emit)
        # Separate warning diagnostic only, after all existing portfolios and alerts.
        from x20_rank_watch import forward as popularity_forward
        popularity_forward(allrows,sources,emit)

def robust(rows):
    """Supplemental 95% intervals only. Completeness remains an independent external check."""
    import numpy as np
    valid=[]
    for e,p,a in rows:
        if p and a=='fit0' and e.get('trio') is None:continue
        new=basket(e,*p[a]) if p else settle(e,e['protect'])
        base=basket(e,*p['paired']) if p else new
        old=settle(e,e['ref'])
        net=new[3]-new[2]
        valid.append([e['day'],e['v'],new[2],new[3],net,net-base[3]+base[2],net-old[3]+old[2]])
    days=sorted({e['day'] for e,p,a in rows})
    out=dict(observed=len(days),graded=len(valid),missing=len(rows)-len(valid))
    if not valid:return out
    rng=np.random.default_rng(20261230)
    def ci(x):
        return np.percentile(x,[2.5,97.5]).round(2).tolist() if len(x) else []
    for axis,lab in enumerate(['day','venue']):
        keys=days if not axis else sorted({e['v'] for e,p,a in rows})
        n=len(keys)
        idx=rng.integers(n,size=(20000,n)) if axis else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        weights=np.column_stack([(idx==i).sum(1) for i in range(n)])
        sums=np.array([[sum(v[j] for v in valid if v[axis]==key) for j in range(2,7)] for key in keys],dtype=np.int64)
        stake,gross,net,dBase,dRef=(weights@sums).T
        use=stake>0
        out[lab]=dict(units=n,roi=ci(100*gross[use]/stake[use]),vsPaired=ci(dBase[use]),vsRef=ci(dRef[use]),
          omitBestNet=int(sums[:,2].sum()-sums[:,2].max()),best=keys[int(np.argmax(sums[:,2]))])
    return out
