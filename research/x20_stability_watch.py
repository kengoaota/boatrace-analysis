"""Independent prospective indicators. The frozen seven methods and review are not mutated."""
from collections import Counter
from itertools import groupby
from x20_replay_cash import summary,settle
from x20_spread_guard import exchange,score
from x20_forward_audit_v1 import digest

START='2026-12-31'
CURRENT='third_place_marginal_fallback'
def values(a):
    s=summary(a)
    gross=sorted([x[4] for x in a],reverse=True)
    return s+[round(100*(s[4]-sum(gross[:10]))/s[3],2) if s[3] else None]
def compare(rows,prior):
    gains=losses=0;delta=[];days=Counter();venues=Counter()
    for y,x in zip(rows,prior,strict=True):
        assert y[:2]==x[:2]
        d=(y[3]-y[2])-(x[3]-x[2])
        delta.append(d);days[x[0]]+=d;venues[x[1]]+=d
        gains+=int(y[4]>0 and x[4]==0);losses+=int(x[4]>0 and y[4]==0)
    total=sum(delta)
    return [gains,losses,total,total-max([0]+delta),total-max([0,*days.values()]),
            total-max([0,*venues.values()]),total-sum(sorted([d for d in delta if d>0],reverse=True)[:10])]
def summarize(batches,reference,extra):
    result={k:values([row[k] for row in batches]) for k in ['new',reference]+extra}
    result['comparison']={k:compare([row['new'] for row in batches],[row[k] for row in batches]) for k in [reference]+extra}
    return result

def robust(batches,reference,extra):
    if len(batches)<1000 or len({r['day'] for r in batches})<14:return None
    import numpy as np
    rng=np.random.default_rng(20261230)
    def ci(a):return np.percentile(a,[2.5,97.5]).round(2).tolist()
    stats={}
    for field in ('day','v'):
        labels=sorted({r[field] for r in batches});n=len(labels)
        idx=rng.integers(n,size=(20000,n)) if field=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        weights=np.column_stack([(idx==i).sum(1) for i in range(n)])
        def total(m):
            amounts=Counter();cost=Counter()
            for a in batches:
                t=a[m];cost[a[field]]+=t[2];amounts[a[field]]+=t[3]
            return np.array([[cost[k],amounts[k]] for k in labels])
        mat=total('new');s,g=(weights@mat).T
        net=mat[:,1]-mat[:,0]
        ans=dict(roi=ci(100*g/s),units=n,omitBest=int(net.sum()-net.max()))
        for name in [reference]+extra:
            m=total(name);ans[name]=ci(weights@(net-m[:,1]+m[:,0]))
        stats[field]=ans
    return stats

def spread_decision(e,p,arm):
    if not p:
        t=(e['protect'],[],[])
        return t,t
    x,y=p[arm]
    return (x,y,[]),exchange(x,y)
def spread_batch(rows):
    # Lock all arrangements before scoring. Incomplete trios never become a loss.
    frozen=[(e,bool(p),*spread_decision(e,p,a)) for e,p,a in rows]
    sha=digest(sorted([[e['k'],e['minute'],alert,t] for e,alert,prior,t in frozen]))
    charged=[]
    for e,alert,prior,new in frozen:
        g=score(e,prior);n=score(e,new)
        if g is None or n is None:continue
        assert g[2]==n[2] and (not alert or n[2]==300)
        charged.append(dict(day=e['day'],v=e['v'],source=e['source'],new=n,gate=g,
            ref=settle(e,e['ref']),alert=alert,changed=prior!=new))
    return sha,charged
def spread_summary(g):
    x=summarize(g,'gate',['ref'])
    for flag in ('alert','changed'):
        a=[r for r in g if r[flag]]
        x[flag]=values([r['new'] for r in a])
        x[flag+'Gate']=values([r['gate'] for r in a])
    return x
def spread_forward(rows,emit):
    pool=[];missing=0
    for day,g in groupby(sorted(rows,key=lambda a:a[0]['day']),key=lambda a:a[0]['day']):
        if day<START:continue
        rows_d=list(g)
        h,batch=spread_batch(rows_d)
        emit('spreadHash_'+day,h)
        emit('spread_'+day,dict(predictions=len(rows_d),missingTrio=len(rows_d)-len(batch),**spread_summary(batch)))
        pool.extend(batch);missing+=len(rows_d)-len(batch)
    if not pool:return
    for label,g in [('all',pool),('current',[r for r in pool if r['source']==CURRENT])]:
        emit('spread_'+label+'_since_20261231',spread_summary(g))
        stress=robust(g,'gate',['ref'])
        if stress:emit('spreadRobust_'+label,stress)
    emit('spreadMissingTrio_since_20261231',missing)

def pair_day(prepared,rows,d,shadow=None,sparse=None):
    from x20_pair_budget import fit
    from x20_pair_probability import distribution,arrange
    g=[p for p in prepared if p['day']==d]
    if not g:return 0,digest([]),[]
    w,size=fit(prepared,rows,d,g[0]['X'].shape)
    ready=[]
    for e in g:
        prob=distribution(e['X'],w)
        b=arrange(prob,e['market'],e['x'])
        if shadow is not None:
            from x20_margin_watch import lock
            shadow.append(lock(e,b['mass80'],prob))
        if sparse is not None:
            from x20_rescue_watch import ordered_pair
            sparse.append(ordered_pair(e,b['mass80'],prob))
        ready.append((e,{m:b[m] for m in ('fit10','mass80')}))
    h=digest([[p['key'],p['minute'],v] for p,v in ready])
    charged=[]
    for p,v in ready:
        r=rows[p['key']]
        charged.append(dict(day=d,v=p['v'],source=p['source'],minute=p['minute'],
              new=settle(r,v['mass80']),fit10=settle(r,v['fit10'])))
    return size,h,charged
def exact_summary(batch):
    ans=summarize(batch,'fit10',[])
    s=ans['new']
    ans.update(meanPoints=round(s[3]/(100*s[0]),3) if s[0] else None,
        passBoth=bool(s[3] and s[1]*5>=4*s[0] and s[4]>=s[3]),minutes=Counter(e['minute'] for e in batch))
    return ans
def pair_forward(data,manifest,emit):
    dates=sorted(d for d in manifest if d>=START)
    if not dates:return
    from x20_pair_budget import prepare
    rows={(r['day'],r['k']):r for r in data}
    assert len(rows)==len(data)
    prepared=prepare(rows)
    pool=[];shadow={};sparse={}
    for d in dates:
        shadow[d]=[];sparse[d]=[]
        size,h,charged=pair_day(prepared,rows,d,shadow[d],sparse[d])
        st=manifest[d]['stats']
        emit('mass80Hash_'+d,h)
        emit('mass80_'+d,dict(train=size,scheduled=st['scheduled'],settled=st['settled'],
             noPair=st['settled']-len(charged),**exact_summary(charged)))
        pool.extend(charged)
    for label,g in [('all',pool),('current',[r for r in pool if r['source']==CURRENT])]:
        emit('mass80_'+label+'_since_20261231',exact_summary(g))
        stress=robust(g,'fit10',[])
        if stress:emit('mass80Robust_'+label,stress)

    from x20_margin_watch import report
    report(shadow,rows,manifest,emit)
    from x20_rescue_watch import report as sparse_report
    sparse_report(sparse,rows,False,emit)
