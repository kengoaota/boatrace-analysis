"""Research only: distinguish unconditional second exclusion and joint exclusion objectives."""
import sys,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
assert len(sys.argv)==6
prior_path=sys.argv.pop()
p=Path(__file__).with_name('raw_second_exclusion_audit.py')
source=p.read_text();anchor='target=actual_lane[ix,candidate].astype(int)'
assert source.count(anchor)==1
exec(compile(source.split(anchor)[0],str(p),'exec'),globals())
prior=np.load(prior_path,allow_pickle=False)
assert np.array_equal(prior['keys'],np.asarray(keys,str)[test])
target=actual_lane[ix,candidate].astype(int)
first_hit=actual_lane[ids,first].astype(bool)
marginal=(marg@lane_map)[ix,candidate]
joint=(marg@pair_map)[ix,pi]
baseline=prior['combined_conditional_30_blend0.5']
assert np.array_equal(baseline[:,0],first[test])
# Unconditional target on every race, including failures of the first exclusion.
# Fit independent marginal and joint heads; the latter cannot exceed the former.
variants=[('marginal30',30,'marginal','tree'),('marginal90',90,'marginal','tree'),
          ('marginal90_linear',90,'marginal','linear'),('joint30',30,'joint','tree'),
          ('joint90',90,'joint','tree')]
preds={name:np.full((N,5),np.nan) for name,*_ in variants}
week=((dates-np.min(dates[test])).astype(int)//7)
for w in np.unique(week[test]):
    dest=np.flatnonzero(test&(week==w));d=dates[dest].min()
    for name,window,obj,kind in variants:
        hist=(dates<d)&(dates>=d-np.timedelta64(window,'D'))&(days>='2026-09-01')
        tr=np.flatnonzero(hist);assert len(tr)>100 and np.all(dates[tr]<d)
        y=target[tr] if obj=='marginal' else target[tr]*first_hit[tr,None]
        if kind=='linear':model=make_pipeline(StandardScaler(),LogisticRegression(C=.03,max_iter=250))
        else:model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=10,learning_rate=.06,early_stopping=False,random_state=20261209)
        model.fit(combined[tr].reshape(-1,combined.shape[-1]),y.ravel())
        preds[name][dest]=model.predict_proba(combined[dest].reshape(-1,combined.shape[-1]))[:,1].reshape(-1,5)
for name,pp in preds.items():assert np.isfinite(pp[test]).all(),name
choices={'current_marginal':models['current_marginal'][test], 'previous_best':baseline}
def add(name,scores):
    a=candidate[test][np.arange(test.sum()),scores.argmax(1)]
    choices[name]=np.column_stack([first[test],a])
for window in (30,90):
    m=preds['marginal'+str(window)][test];j=np.minimum(preds['joint'+str(window)][test],m)
    for weight in (.5,1.0):
        pm=(1-weight)*marginal[test]+weight*m
        pj=(1-weight)*joint[test]+weight*j
        for mix in (0.,.5,1.):
            add(f'window{window}_blend{weight}_jointweight{mix}',(1-mix)*pm+mix*pj)
add('linear90_marginal_blend0.5',.5*marginal[test]+.5*preds['marginal90_linear'][test])
# Selection policy is chronological: pick per venue based on previous test
# weeks only, shrink sparse venue history to nationwide results.
# Retain initial model for the first 30 days, then choose via prior evidence.
names=list(choices);test_dates=dates[test];test_venues=venues[test]
truth_lanes=actual_lane[test];idx=np.arange(test.sum())
h2=np.stack([truth_lanes[idx,p[:,1]].astype(bool) for p in choices.values()],axis=1)
h1=truth_lanes[idx,first[test]].astype(bool)
both=h2&h1[:,None]
for obj,util in [('second',h2.astype(float)),('balanced',.5*h2+.5*both)]:
    out=baseline.copy()
    for d in np.unique(test_dates):
        tr=(test_dates<d)&(test_dates>=d-np.timedelta64(30,'D'))
        if tr.sum()<1000:continue
        global_score=util[tr].mean(0)
        for v in np.unique(test_venues[test_dates==d]):
            mask=(test_dates==d)&(test_venues==v);local=tr&(test_venues==v)
            score=(util[local].sum(0)+200*global_score)/(local.sum()+200)
            # Conservative tie/near-tie preference to previous best.
            k=int(np.argmax(score+np.array([.002 if n=='previous_best' else 0 for n in names])))
            out[mask]=choices[names[k]][mask]
    choices['chronological_venue_'+obj]=out
dd=np.unique(test_dates);dm=[test_dates==d for d in dd];dn=np.array([m.sum() for m in dm])
draw=np.random.default_rng(20261209).integers(0,len(dd),(4000,len(dd)))
base2=truth_lanes[idx,baseline[:,1]].astype(bool);baseboth=base2&h1
def metrics(a,b,mask):
    n=int(mask.sum())
    if not n:return {'n':0}
    return {'n':n,'first_n':int(a[mask].sum()),'second_n':int(b[mask].sum()),'both_n':int((a&b)[mask].sum()),
            'first_pct':float(100*a[mask].mean()),'second_pct':float(100*b[mask].mean()),'both_pct':float(100*(a&b)[mask].mean())}
def delta(a,b):
    diff=a.astype(int)-b.astype(int);s=np.array([diff[m].sum() for m in dm])
    return {'pp':float(100*diff.mean()),'ci95_pp':(100*np.quantile(s[draw].sum(1)/dn[draw].sum(1),[.025,.975])).tolist()}
report={'research_only':True,'production_eligible':False,'n':int(test.sum()),'features':combined.shape[-1],'period':[str(dd.min()),str(dd.max())],
'limitations':['Repeated historical cohort; no independent prospective evidence','Training limited to September onward; 90-day window expands initially','Historical exhibition timestamps not individually verified','No odds, wagering or production changes','Pointwise confidence intervals not adjusted for multiple comparisons'],'models':{}}
for name,pick in choices.items():
    assert np.array_equal(pick[:,0],first[test]) and (pick[:,0]!=pick[:,1]).all()
    a=truth_lanes[idx,pick[:,0]].astype(bool);b=truth_lanes[idx,pick[:,1]].astype(bool)
    report['models'][name]={'all':metrics(a,b,np.ones(len(a),bool)),'second_delta_vs_previous':delta(b,base2),'both_delta_vs_previous':delta(a&b,baseboth),
      'monthly':{m:metrics(a,b,np.char.startswith(days[test],m)) for m in sorted(set(d[:7] for d in days[test]))},
      'venue':{str(v+1):metrics(a,b,test_venues==v) for v in sorted(set(test_venues))}}
Path('objective-second-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{k:{x:y for x,y in v.items() if x!='venue'} for k,v in report['models'].items()}}
Path('objective-second-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
np.savez_compressed('objective-second-exclusion-picks.npz',keys=prior['keys'],**choices)
print(json.dumps(summary,ensure_ascii=False))
