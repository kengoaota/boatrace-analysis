"""Research-only chronological stability of frozen candidate probabilities."""
import json,sys
from pathlib import Path
from itertools import combinations
import numpy as np
from annual_order_audit import ORD
z=np.load(sys.argv[1],allow_pickle=False)
c=np.load(sys.argv[2],allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
days=np.array([str(x[0]) for x in z['keys']])
venues=np.array([int(x[1]) for x in z['keys']])
cal=(days>='2026-09-01')&(days<'2026-10-01')
test=days>='2026-10-01';N=len(days);ids=np.arange(N)
assert (N,int(cal.sum()),int(test.sum()))==(24078,4553,9795)
orders=np.asarray(ORD,dtype=int);truth=z['truth3t'].astype(int)
sets=np.array(list(combinations(range(6),3)))
mapping=(~(orders[:,:,None]==np.arange(6)).any(1))[:,sets].all(2).astype(float)
assert np.all(mapping.sum(1)==1)
assert np.array_equal(c['truth'],mapping[truth].argmax(1))
group=mapping.argmax(1)
q=z['t_G_independent_positions'].astype(float);q/=q.sum(1,keepdims=True)
base=q@mapping;assert (base>0).all()
models={'G_reference':q}
for name in ('mean_probability','venue_calibrated_mean'):
    p=c[name].astype(float);p/=p.sum(1,keepdims=True)
    a=q*(p/base)[:,group];a/=a.sum(1,keepdims=True);models[name]=a
dates=days.astype('datetime64[D]')
evaldays=np.unique(dates[test]);rng=np.random.default_rng(20261209)
draw=rng.integers(0,len(evaldays),size=(4000,len(evaldays)))
daily_masks=[test&(dates==d) for d in evaldays]
daily_n=np.array([m.sum() for m in daily_masks])
def paired(a,b):
    dif=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    d=np.array([dif[m].sum() for m in daily_masks])
    samples=d[draw].sum(1)/daily_n[draw].sum(1)
    return {'delta':float(d.sum()/test.sum()),'ci95':[float(x) for x in np.quantile(samples,[.025,.975])]}
def stats(count,hit,mask):
    n=int(mask.sum())
    if not n:return None
    return {'n':n,'success':int(hit[mask].sum()),'retention_pct':float(100*hit[mask].mean()),'mean_candidates':float(count[mask].mean())}
def describe(count,hit):
    return {'all':stats(count,hit,test),
        'monthly':{d:stats(count,hit,test&np.char.startswith(days,d)) for d in sorted(set(x[:7] for x in days[test]))},
        'venue':{str(v):stats(count,hit,test&(venues==v)) for v in sorted(set(venues[test]))}}
def quantile(x,target):
    n=len(x);assert n
    k=int(np.ceil((n+1)*target))
    return float(np.sort(x)[k-1]) if k<=n else 1.
def mix_quantile(g,l,target):
    # Fixed shrinkage weight: equivalent to 200 global prior observations.
    if not len(l):return quantile(g,target)
    w=len(l)/(len(l)+200.)
    gs=np.sort(g);ls=np.sort(l);u=np.sort(np.concatenate([gs,ls]))
    cdf=(1-w)*np.searchsorted(gs,u,side='right')/len(gs)+w*np.searchsorted(ls,u,side='right')/len(ls)
    t=min(1.,target*(len(l)+201.)/(len(l)+200.))
    return float(u[min(np.searchsorted(cdf,t),len(u)-1)])
ranks={};before={};scores={}
for name,p in models.items():
    rank=np.argsort(-p,axis=1,kind='stable')
    ranks[name]=(rank==truth[:,None]).argmax(1)+1
    before[name]=np.c_[np.zeros(N),np.cumsum(np.take_along_axis(p,rank,axis=1),axis=1)[:,:-1]]
    scores[name]=before[name][ids,ranks[name]-1]
report={'research_only':True,'virtual_only':True,'production_eligible':False,'n':int(test.sum()),
 'date_range':[str(evaldays.min()),str(evaldays.max())],'bootstrap_days':len(evaldays),'bootstrap_draws':len(draw),
 'limitations':['Historical test period has been used in prior research; intervals are descriptive, not fresh confirmation',
 'Pointwise day-cluster bootstrap intervals, not adjusted for multiple comparisons or longer serial dependence',
 'Frozen venue model fit uses September; rolling thresholds use previous dates only but cannot undo that original fit',
 'No odds, payouts, profitability conclusions, real wagers or production changes'],
 'fixed_count':{},'rolling':{},'probability_quality':{}}
for name,p in models.items():
    loss=-np.log(np.maximum(p[ids,truth],1e-15));brier=(p*p).sum(1)-2*p[ids,truth]+1
    report['probability_quality'][name]={'logloss':float(loss[test].mean()),'brier':float(brier[test].mean()),
        'logloss_delta_vs_G':paired(loss,-np.log(np.maximum(q[ids,truth],1e-15))),
        'brier_delta_vs_G':paired(brier,(q*q).sum(1)-2*q[ids,truth]+1)}
    report['fixed_count'][name]={}
    for k in (6,12,18,24,30,40,60,80,100):
        hit=ranks[name]<=k;h0=ranks['G_reference']<=k
        report['fixed_count'][name][str(k)]={**describe(np.full(N,k),hit),
            'paired_retention_delta_pp':paired(hit.astype(float)*100,h0.astype(float)*100)}
    if name=='G_reference':continue
    report['rolling'][name]={}
    for target in (.8,.85,.9,.95,.98):
        b=before[name];s=scores[name];r=ranks[name]
        static=np.clip((b<=quantile(s[cal],target)).sum(1),1,120)
        static_hit=r<=static
        methods={'static_sep':static}
        for window in (30,60):
            glob=np.ones(N,int);local=np.ones(N,int)
            for d in evaldays:
                hist=(dates<d)&(dates>=d-np.timedelta64(window,'D'))&(days>='2026-09-01')
                today=dates==d
                assert hist.sum()>100 and not (hist&today).any()
                gs=s[hist];th=quantile(gs,target)
                glob[today]=np.clip((b[today]<=th).sum(1),1,120)
                for v in np.unique(venues[today]):
                    m=today&(venues==v);ls=s[hist&(venues==v)]
                    thv=mix_quantile(gs,ls,target)
                    local[m]=np.clip((b[m]<=thv).sum(1),1,120)
            methods['rolling_global_'+str(window)]=glob
            methods['rolling_venue_'+str(window)]=local
        out={}
        for method,k in methods.items():
            h=r<=k;d=describe(k,h)
            d['paired_retention_delta_pp_vs_static']=paired(h.astype(float)*100,static_hit.astype(float)*100)
            d['paired_count_delta_vs_static']=paired(k,static)
            d['min_venue_retention_pct']=min(v['retention_pct'] for v in d['venue'].values())
            d['max_venue_retention_pct']=max(v['retention_pct'] for v in d['venue'].values())
            out[method]=d
        report['rolling'][name][str(target)]=out
Path('coverage-stability-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
def compact(d):return {k:v for k,v in d.items() if k not in ('venue','monthly')}
summary={**report,'fixed_count':{m:{k:compact(v) for k,v in x.items()} for m,x in report['fixed_count'].items()},'rolling':{m:{t:{a:compact(b) for a,b in v.items()} for t,v in x.items()} for m,x in report['rolling'].items()}}
Path('coverage-stability-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({'n':report['n'],'dates':report['date_range'],'probability_quality':report['probability_quality'],'fixed_18':{m:a['18'] for m,a in summary['fixed_count'].items()},'rolling_90':{m:a['0.9'] for m,a in summary['rolling'].items()}},ensure_ascii=False))
