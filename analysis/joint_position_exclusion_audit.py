"""Research-only joint position exclusion and candidate retention diagnostics."""
import json,sys
from pathlib import Path
from itertools import combinations
import numpy as np
from annual_order_audit import ORD
z=np.load(sys.argv[1],allow_pickle=False)
c=np.load(sys.argv[2],allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
days=np.array([x[0] for x in keys]);venue=np.array([x[1] for x in keys]);test=days>='2026-10-01'
N=len(keys);assert N==24078 and test.sum()==9795
orders=np.asarray(ORD,dtype=int)
truth=z['truth3t'].astype(int);actual=orders[truth]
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
ids=np.arange(N)
# Deterministic predeclared policies. No selection using result labels.
def summarize(keep,mask):
    n=int(mask.sum())
    if not n:return None
    count=keep.sum(1);hit=keep[ids,truth]
    x=count[mask];h=hit[mask];total=int(x.sum())
    return {'n':n,'success':int(h.sum()),'retention_pct':float(100*h.mean()),
            'mean_candidates':float(x.mean()),'min_candidates':int(x.min()),'max_candidates':int(x.max()),
            'candidate_reduction_pct':float(100*(1-x.mean()/120)),
            'uniform_reference_retention_pct':float(100*x.mean()/120),
            'candidate_count_distribution':{str(v):int((x==v).sum()) for v in np.unique(x)}}
def describe(keep,p):
    assert keep.shape==(N,120) and keep.any(1).all()
    out={'all':summarize(keep,test),'monthly':{m:summarize(keep,test&np.char.startswith(days,m)) for m in sorted(set(d[:7] for d in days[test]))},
         'venue':{str(v):summarize(keep,test&(venue==v)) for v in sorted(set(venue[test]))}}
    confidence=(p*keep).sum(1);hit=keep[ids,truth]
    out['all']['mean_model_retention_pct']=float(100*confidence[test].mean())
    out['all']['brier']=float(np.mean((confidence[test]-hit[test])**2))
    return out
report={'research_only':True,'virtual_only':True,'production_eligible':False,
        'test_n':int(test.sum()),'dates':[str(min(days[test])),str(max(days[test]))],
        'limitations':['Same historical evaluation cohort already studied; no new prospective evidence',
                       'Position-specific probabilities preserve frozen G conditional order; no independent position refit',
                       'Uniform reference is candidate fraction, not a calibrated racing model',
                       'No odds, payouts or profit conclusions; no real wagering or production change'],
        'models':{}}
# All patterns are evaluated on the same 9795 races; no selective omission.
patterns=[(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1),
          (2,1,1),(1,2,1),(1,1,2),(2,2,2),(3,1,1)]
for name,p in models.items():
    pos=np.stack([p@(orders[:,j,None]==np.arange(6)).astype(float) for j in range(3)],axis=1)
    ranked=np.argsort(pos,axis=2,kind='stable')
    result={}
    for pattern in patterns:
        keep=np.ones((N,120),bool)
        for j,k in enumerate(pattern):
            if k:
                keep &= ~(orders[None,:,j,None]==ranked[:,j,None,:k]).any(2)
        result['position_'+'_'.join(map(str,pattern))]=describe(keep,p)
    # Whole-boat exclusion reference, as used by previous studies.
    marginal=pos.sum(1);low=marginal.argmin(1)
    keep=~(orders[None,:,:]==low[:,None,None]).any(2)
    result['global_one']=describe(keep,p)
    # One exclusion per position, all 216 legal lane triples evaluated for
    # each race. Maximize probability retained subject to the SAME number
    # of remaining candidates as independent positional exclusion.
    from itertools import product
    rules=np.array(list(product(range(6),repeat=3)))
    matrices=(orders[None,:,:]!=rules[:,None,:]).all(2)
    sizes=matrices.sum(1)
    independent=(orders[None,:,:]!=ranked[:,:,0][:,None,:]).all(2)
    target=independent.sum(1)
    scores=p@matrices.T
    scores=np.where(sizes[None,:]==target[:,None],scores,-np.inf)
    best=scores.argmax(1);keep=matrices[best]
    assert np.array_equal(keep.sum(1),target)
    result['joint_position_1_1_1_same_count']=describe(keep,p)
    report['models'][name]=result
Path('joint-position-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{m:{r:a['all'] for r,a in v.items()} for m,v in report['models'].items()}}
Path('joint-position-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False))
