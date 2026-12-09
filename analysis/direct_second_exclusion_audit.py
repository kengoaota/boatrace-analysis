"""Research-only: learn the second exclusion directly, conditional on the first."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
# Reuse the exact cohort and previous baselines.
p=Path(__file__).with_name('second_exclusion_audit.py')
src=p.read_text();anchor='def measures(pick,mask):'
assert src.count(anchor)==1
exec(compile(src.split(anchor)[0],str(p),'exec'),globals())
c=g['c'];z=g['z'];o=g['o']
candidate=np.array([np.delete(np.arange(6),i) for i in first])
assert candidate.shape==(N,5)
ix=np.arange(N)[:,None];fi=first[:,None]
pair_idx=np.zeros((6,6),int)
for k,(a,b) in enumerate(pairs):pair_idx[a,b]=pair_idx[b,a]=k
pi=pair_idx[fi,candidate]
features=[]
def append(a):
    a=np.asarray(a,dtype=float);assert a.shape==(N,5)
    features.append(a)
def broadcast(a):return np.broadcast_to(a[:,None],(N,5))
def distribution(m):
    m=np.asarray(m,dtype=float);m/=m.sum(1,keepdims=True)
    lp=m@lane_map;pp=m@pair_map
    cond=pp[ix,pi]/np.maximum(lp[ids,first,None],1e-8)
    for a in (lp[ix,candidate],pp[ix,pi],cond,broadcast(lp[ids,first]),lp[ix,candidate]-lp[ix,candidate].max(1,keepdims=True)):
        append(a)
    return cond
baseline_cond=distribution(marg.copy())
for name in ('G_reference','X_recent','X_opponents','X_exhibition','X_combined','mean_probability'):
    distribution(c[name])
# Frozen entry, ability, equipment, recent-form and exhibition models give
# complementary pre-race signals without rereading raw histories.
for name in sorted(k for k in z.files if k.startswith('t_')):
    q=np.asarray(z[name],dtype=float);q/=q.sum(1,keepdims=True)
    for pos in range(3):
        lp=q@(o[:,pos,None]==np.arange(6))
        append(lp[ix,candidate]);append(broadcast(lp[ids,first]))
for a in (candidate/5,broadcast(first/5),np.abs(candidate-fi)/5,broadcast(venues/23)):
    append(a)
for lane in range(6):
    append(candidate==lane);append(broadcast(first==lane))
for v in range(24):append(broadcast(venues==v))
X=np.stack(features,axis=2).astype(np.float32)
assert np.isfinite(X).all()
target=actual_lane[ix,candidate].astype(int);first_hit=actual_lane[ids,first].astype(bool)
# Each fitted model is trained exclusively on earlier dates, and conditional
# models learn from races whose first choice actually missed the top three.
# No conditioning on the outcome at prediction time.
preds={}
for window in (30,60):
    for name in ('logistic','boost_conditional','boost_joint'):
        preds[f'{name}_{window}']=np.full((N,5),np.nan)
dates_test=np.unique(dates[test]);start=dates_test.min()
week=((dates-start).astype(int)//7)
for w in np.unique(week[test]):
    dest=np.flatnonzero(test&(week==w));d=dates[dest].min()
    for window in (30,60):
        hist=(dates<d)&(dates>=d-np.timedelta64(window,'D'))&(days>='2026-09-01')
        assert np.all(dates[hist]<d)
        for name in ('logistic','boost_conditional','boost_joint'):
            tr=np.flatnonzero(hist if name=='boost_joint' else hist&first_hit)
            assert len(tr)>100
            a=X[tr].reshape(-1,X.shape[-1]);y=target[tr].ravel()
            if name=='boost_joint':y=(target[tr]*first_hit[tr,None]).ravel()
            if name=='logistic':
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.03,max_iter=200))
            else:
                model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=10,learning_rate=.06,early_stopping=False,random_state=20261209)
            model.fit(a,y)
            pp=model.predict_proba(X[dest].reshape(-1,X.shape[-1]))[:,1].reshape(-1,5)
            preds[f'{name}_{window}'][dest]=pp
for name,pp in preds.items():
    assert np.isfinite(pp[test]).all()
    for weight in (0.5,1.0):
        s=baseline_cond.copy()
        # Convex blend of conditional ranks and direct estimates. Joint scores
        # scaled by first probability for comparison only.
        a=pp[test]
        if name.startswith('boost_joint'):a=np.clip(a/np.maximum((marg@lane_map)[test,first[test],None],1e-6),0,1)
        s[test]=(1-weight)*baseline_cond[test]+weight*a
        pick=candidate[ids,s.argmax(1)]
        models[f'{name}_blend{weight}']=np.column_stack([first,pick])
def stats(pick,mask):
    h=actual_lane[ids[:,None],pick].astype(bool)[mask]
    return {'n':len(h),'first_n':int(h[:,0].sum()),'second_n':int(h[:,1].sum()),'both_n':int(h.all(1).sum()),'first_pct':float(100*h[:,0].mean()),'second_pct':float(100*h[:,1].mean()),'both_pct':float(100*h.all(1).mean())}
base=actual_lane[ids[:,None],models['current_marginal']].all(1)
dd=np.unique(dates[test]);dm=[test&(dates==d) for d in dd];dn=np.array([m.sum() for m in dm])
draw=np.random.default_rng(20261209).integers(0,len(dd),(4000,len(dd)))
report={'research_only':True,'production_eligible':False,'n':int(test.sum()),'period':[str(dd.min()),str(dd.max())],'features':X.shape[-1],
'limitations':['Same previously examined historical cohort; not prospective','Frozen meta-model scores include September calibration; rolling classifier never uses same or future dates','Feature proxies from frozen entry, exhibition, form and history models; no new raw-data extraction','No odds or profitability analysis; full common cohort retained','Multiple comparisons are exploratory'],'models':{}}
for name,pick in models.items():
    h=actual_lane[ids[:,None],pick].all(1)
    ds=np.array([(h[m].astype(int)-base[m].astype(int)).sum() for m in dm])
    report['models'][name]={'all':stats(pick,test),'delta_pp':float(100*(h[test].mean()-base[test].mean())),'ci95_pp':(100*np.quantile(ds[draw].sum(1)/dn[draw].sum(1),[.025,.975])).tolist(),
      'monthly':{m:stats(pick,test&np.char.startswith(days,m)) for m in sorted(set(x[:7] for x in days[test]))},
      'venue':{str(v+1):stats(pick,test&(venues==v)) for v in sorted(set(venues[test]))}}
Path('direct-second-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{k:{x:y for x,y in v.items() if x!='venue'} for k,v in report['models'].items()}}
Path('direct-second-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False))
