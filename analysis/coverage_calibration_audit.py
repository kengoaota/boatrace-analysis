"""Research only: candidate coverage and temporal calibration, no wagering."""
import json,sys
from pathlib import Path
import numpy as np
from itertools import combinations
from annual_order_audit import ORD
z=np.load(sys.argv[1],allow_pickle=False)
c=np.load(sys.argv[2],allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
days=np.array([k[0] for k in keys]);venue=np.array([k[1] for k in keys])
cal=(days>='2026-09-01')&(days<'2026-10-01');test=days>='2026-10-01'
N=len(keys);assert (N,int(cal.sum()),int(test.sum()))==(24078,4553,9795)
orders=np.asarray(ORD,dtype=int);truth=z['truth3t'].astype(int);ids=np.arange(N)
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
def stats(count,hit,mask):
    n=int(mask.sum())
    if not n:return None
    k=count[mask];h=hit[mask]
    return {'n':n,'success':int(h.sum()),'retention_pct':float(100*h.mean()),
            'mean_candidates':float(k.mean()),'median_candidates':float(np.median(k)),
            'p90_candidates':float(np.quantile(k,.9)), 'min_candidates':int(k.min()),
            'max_candidates':int(k.max()),'reduction_pct':float(100*(1-k.mean()/120))}
def describe(count,hit):
    assert (count>=1).all() and (count<=120).all()
    return {'all':stats(count,hit,test),
            'monthly':{m:stats(count,hit,test&np.char.startswith(days,m)) for m in sorted(set(d[:7] for d in days[test]))},
            'venue':{str(v):stats(count,hit,test&(venue==v)) for v in sorted(set(venue[test]))}}
def quantile(x,coverage):
    n=len(x);assert n
    k=int(np.ceil((n+1)*coverage))
    return float(np.sort(x)[min(k,n)-1]) if k<=n else 1.0
report={'research_only':True,'virtual_only':True,'production_eligible':False,
 'calibration_n':int(cal.sum()),'test_n':int(test.sum()),'dates':[str(min(days[test])),str(max(days[test]))],
 'limitations':['Historical holdout reused in earlier research, not new prospective evidence',
 'September calibration only; temporal drift means no formal future coverage guarantee',
 'Historical exhibition timing not individually established',
 'Probability ordering is a comparison benchmark, not evidence of profitability',
 'No odds, payout or real wagers; no production changes'],
 'models':{}}
for name,p in models.items():
    rank=np.argsort(-p,axis=1,kind='stable')
    ranked=np.take_along_axis(p,rank,axis=1)
    cum=np.cumsum(ranked,axis=1)
    true_rank=(rank==truth[:,None]).argmax(1)+1
    # Include the candidate that crosses the threshold. Score is cumulative
    # probability before the true candidate, so coverage is directly auditable.
    before=np.c_[np.zeros(N),cum[:,:-1]]
    true_score=before[ids,true_rank-1]
    out={'fixed_count':{},'matched_count':{},'calibrated_coverage':{}}
    for k in (6,12,18,24,30,40,60,80,100):
        count=np.full(N,k)
        out['fixed_count'][str(k)]=describe(count,true_rank<=count)
    pos=np.stack([p@(orders[:,j,None]==np.arange(6)).astype(float) for j in range(3)],axis=1)
    low=np.argsort(pos,axis=2,kind='stable')
    for pat in ((1,0,0),(1,1,0),(1,1,1),(2,1,1),(3,1,1),(2,2,2)):
        keep=np.ones((N,120),bool)
        for j,k in enumerate(pat):
            if k:keep &= ~(orders[None,:,j,None]==low[:,j,None,:k]).any(2)
        count=keep.sum(1);h=keep[ids,truth];r=true_rank<=count
        out['matched_count']['_'.join(map(str,pat))]={'position':describe(count,h),'probability_rank':describe(count,r),
        'paired_gain_count':int((r[test].astype(int)-h[test].astype(int)).sum())}
    for coverage in (.8,.85,.9,.95,.98):
        threshold=quantile(true_score[cal],coverage)
        count=np.clip((before<=threshold).sum(1),1,120)
        hit=true_rank<=count
        out['calibrated_coverage'][str(coverage)]={'threshold':threshold,
            'calibration':stats(count,hit,cal),'test':describe(count,hit)}
    report['models'][name]=out
Path('coverage-calibration-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
compact={**report,'models':{m:{'fixed_count':{k:x['all'] for k,x in a['fixed_count'].items()},
'matched_count':{k:{'position':v['position']['all'],'probability_rank':v['probability_rank']['all'],'paired_gain_count':v['paired_gain_count']} for k,v in a['matched_count'].items()},
'calibrated_coverage':{k:{'threshold':v['threshold'],'calibration':v['calibration'],'test':v['test']['all']} for k,v in a['calibrated_coverage'].items()}} for m,a in report['models'].items()}}
Path('coverage-calibration-summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2))
print(json.dumps(compact,ensure_ascii=False))
