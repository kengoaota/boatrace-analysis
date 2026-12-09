"""Research only: second-exclusion selection, chronological same-cohort audit."""
import json,sys
from pathlib import Path
from itertools import combinations
import numpy as np
p=Path(__file__).with_name('conditional_order_calibration_audit.py')
src=p.read_text();anchor="models={'X18_reference':q}"
assert src.count(anchor)==1
g={'__name__':'__main__','__file__':str(p)}
exec(compile(src.split(anchor)[0],str(p),'exec'),g)
marg=g['marg'];test=g['test'];dates=g['dates'];days=g['days'];venues=g['venues'];ids=g['ids']
sets=g['sets'];group=g['group'];truth=g['truth'];N=len(days)
absent=np.eye(20)[group[truth]]
pairs=np.array(list(combinations(range(6),2)))
lanes=np.arange(6)
lane_map=(sets[:,:,None]==lanes).any(1).astype(float)
pair_map=(sets[:,None,:,None]==pairs[None,:,None,:]).any(2).all(2).astype(float)
actual_lane=absent@lane_map
actual_pair=absent@pair_map
first=(marg@lane_map).argmax(1)
base_order=np.argsort(-(marg@lane_map),axis=1,kind='stable')
allowed=(pairs[None,:,:]==first[:,None,None]).any(2)
assert np.all(allowed.sum(1)==5)
def select(m,mode):
    lp=m@lane_map;pp=m@pair_map
    if mode=='marginal': return base_order[:,:2]
    if mode=='fixed_first': 
        idx=np.where(allowed,pp,-1).argmax(1);chosen=pairs[idx]
        return np.column_stack([first,np.where(chosen[:,0]==first,chosen[:,1],chosen[:,0])])
    idx=pp.argmax(1);chosen=pairs[idx]
    swap=lp[ids,chosen[:,0]]<lp[ids,chosen[:,1]]
    return np.where(swap[:,None],chosen[:,::-1],chosen)
models={'current_marginal':select(marg,'marginal'),'fixed_first_joint':select(marg,'fixed_first'),'joint_best_pair':select(marg,'joint')}
# Apply prior-date observed / expected corrections to 20 absent sets.
# Fixed smoothing, no tuning against October-December outcomes.
for window in (30,60):
    calibrated=marg.copy()
    for d in np.unique(dates[test]):
        hist=(dates<d)&(dates>=d-np.timedelta64(window,'D'))&(days>='2026-09-01')
        ix=np.flatnonzero(test&(dates==d));h=np.flatnonzero(hist)
        assert len(h)>100 and np.all(dates[h]<d)
        global_ratio=(absent[h].sum(0)+20)/(marg[h].sum(0)+20)
        for v in np.unique(venues[ix]):
            dest=ix[venues[ix]==v];local=h[venues[h]==v]
            exp=marg[local].sum(0);obs=absent[local].sum(0)
            # Global prior of 100 expected observations per set ratio (5 per set).
            ratio=(obs+5*global_ratio)/(exp+5)
            z=marg[dest]*ratio
            calibrated[dest]=z/z.sum(1,keepdims=True)
    assert np.allclose(calibrated.sum(1),1)
    models[f'rolling{window}_fixed_first']=select(calibrated,'fixed_first')
    models[f'rolling{window}_joint']=select(calibrated,'joint')
def measures(pick,mask):
    h=actual_lane[ids[:,None],pick].astype(bool)
    h=h[mask];both=h.all(1)
    return {'n':len(h),'first_n':int(h[:,0].sum()),'second_n':int(h[:,1].sum()),'both_n':int(both.sum()),
      'first_pct':float(100*h[:,0].mean()),'second_pct':float(100*h[:,1].mean()),'both_pct':float(100*both.mean()),
      'second_given_first_pct':float(100*both.sum()/max(h[:,0].sum(),1))}
base=actual_lane[ids[:,None],models['current_marginal']].all(1)
dd=np.unique(dates[test]);dm=[test&(dates==d) for d in dd]
draw=np.random.default_rng(20261209).integers(0,len(dd),(4000,len(dd)));dn=np.array([m.sum() for m in dm])
report={'research_only':True,'production_eligible':False,'n':int(test.sum()),'period':[str(dd.min()),str(dd.max())],
'limitations':['Previously examined historical cohort; no independent prospective claim','Same races for every method; no odds or wagering','Fixed first preserved for fixed_first variants','Rolling calibration uses only earlier dates'],'models':{}}
for name,pick in models.items():
    assert np.all(pick[:,0]!=pick[:,1])
    h=actual_lane[ids[:,None],pick].all(1)
    delta=h.astype(int)-base.astype(int)
    ds=np.array([delta[m].sum() for m in dm])
    report['models'][name]={'all':measures(pick,test),'changed_pair_n':int((test&np.any(np.sort(pick,axis=1)!=np.sort(models['current_marginal'],axis=1),axis=1)).sum()),
      'both_delta_pp':float(100*delta[test].mean()),'both_delta_ci95_pp':(100*np.quantile(ds[draw].sum(1)/dn[draw].sum(1),[.025,.975])).tolist(),
      'monthly':{m:measures(pick,test&np.char.startswith(days,m)) for m in sorted(set(x[:7] for x in days[test]))},
      'venue':{str(v+1):measures(pick,test&(venues==v)) for v in sorted(set(venues[test]))}}
Path('second-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{k:{x:y for x,y in v.items() if x!='venue'} for k,v in report['models'].items()}}
Path('second-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False))
