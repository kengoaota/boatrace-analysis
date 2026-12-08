"""Research only: direct non-top-three model; fixed chronological holdout."""
import sys,json,sqlite3
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
from annual_order_audit import data,ORD
dbpath,prob=sys.argv[1:]
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    keys,x,y,pay,coverage=data(db)
dates=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
train=dates<='2026-06-30';test=dates>='2026-08-01'
assert train.sum()>5000 and test.sum()>5000
assert max(dates[train])<min(dates[test])
absent=~(y[:,:,None]==np.arange(6)).any(1)
# Raw entry features, race-relative strength, and strongest other entrant.
# Pre-race entry features only. No payouts, odds or actual starts as predictors.
base=x[:,:,9:13]
rel=base-base.mean(1,keepdims=True)
rank=(base[:,:,None,:]>base[:,None,:,:]).sum(2)/5
neighbor=np.zeros_like(base)
neighbor[:,1:]=base[:,1:]-base[:,:-1]
X=np.concatenate((np.ones((*x.shape[:2],1)),x,rel,rank,neighbor),axis=2)
del x
c={k:np.array(list(combinations(range(6),k))) for k in (1,2,3)}
sets=c[3]
inc=(sets[:,:,None]==np.arange(6)).any(1).astype(float)
actual_event={k:absent[:,a].all(2) for k,a in c.items()}
truth=actual_event[3].argmax(1)
assert actual_event[3].sum(1).min()==1 and actual_event[3].sum(1).max()==1
def fit_binary(features):
    a=X[train,:,:features].reshape(-1,features);t=absent[train].ravel().astype(float)
    def obj(w):
        s=a@w;p=expit(s)
        return float(np.mean(np.logaddexp(0,s)-t*s)+.002*np.dot(w,w)),a.T@(p-t)/len(t)+.004*w
    res=minimize(obj,np.zeros(features),jac=True,method='L-BFGS-B',options={'maxiter':250})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x
def fit_joint(features):
    a=X[train,:,:features];t=truth[train]
    def obj(w):
        s=(a@w)@inc.T;logp=s-logsumexp(s,axis=1,keepdims=True);p=np.exp(logp)
        p[np.arange(len(t)),t]-=1
        return float(-logp[np.arange(len(t)),t].mean()+.002*np.dot(w,w)),np.einsum('nl,nld->d',p@inc,a)/len(t)+.004*w
    res=minimize(obj,np.zeros(features),jac=True,method='L-BFGS-B',options={'maxiter':250})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x
# Match frozen historical forecasts, retaining every shared Aug-Dec race.
z=np.load(prob,allow_pickle=False)
zk=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
index={k:i for i,k in enumerate(keys)}
pairs=[(i,index[k]) for i,k in enumerate(zk) if k in index and k[0]>='2026-08-01']
zi,ii=np.array(pairs).T
assert len(ii)>5000
assert (y[ii]==np.asarray(ORD)[z['truth3t'][zi].astype(int)]).all()
events={k:(inc[:,a].sum(2)==k).astype(float) for k,a in c.items()}
ord_abs=~(np.asarray(ORD)[:,:,None]==np.arange(6)).any(1)
frozen_events={k:ord_abs[:,a].all(2).astype(float) for k,a in c.items()}
report={'research_only':True,'virtual_only':True,'production_eligible':False,
'train_n':int(train.sum()),'coverage':coverage,'test_n':int(test.sum()),'common_n':len(ii),
'train_through':'2026-06-30','test_from':'2026-08-01','test_through':str(max(dates[test])),
'limitations':['Historical entry publication timestamps not proven individually','Common cohort restricts to complete historical rows, report full eligible cohort separately','No profitability or live promotion; previously studied historical period, not independent prospective evidence','Joint model uses additive boat scores conditioned on exactly three exclusions, not explicit racer-pair identities'],
'models':{}}
def metrics(k,pick,idx,confidence=None):
    success=actual_event[k][idx,pick];out={'n':len(idx),'success':int(success.sum()),'success_pct':float(100*success.mean())}
    if confidence is not None:
        out['mean_confidence_pct']=float(100*confidence.mean())
        out['brier']=float(np.mean((confidence-success)**2))
        bins=[]
        for lo,hi in [(0,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.000001)]:
            b=(confidence>=lo)&(confidence<hi)
            if b.any():bins.append({'from':lo,'to':min(hi,1),'n':int(b.sum()),'success_pct':float(100*success[b].mean()),'mean_confidence_pct':float(100*confidence[b].mean())})
        out['confidence_bins']=bins
    return out
def describe(k,idx,score,valid_prob):
    pick=score.argmax(1);conf=score[np.arange(len(idx)),pick] if valid_prob else None
    m=metrics(k,pick,idx,conf)
    m['monthly']={}
    for month in sorted(set(d[:7] for d in dates[idx])):
        b=np.char.startswith(dates[idx],month)
        m['monthly'][month]=metrics(k,pick[b],idx[b],conf[b] if conf is not None else None)
    m['venue']={str(v):metrics(k,pick[b],idx[b],conf[b] if conf is not None else None) for v in sorted(set(venues[idx])) for b in [venues[idx]==v]}
    return m
allidx=np.flatnonzero(test)
# Descriptive venue volatility audit: equal time range, no selections using payouts.
# Payout values are actual 100-yen winning trifecta payouts; no betting simulation.
def venue_profile(idx):
    a=y[idx]; b=pay[idx]
    return {'n':len(idx),'lane1_loss_pct':float(100*(a[:,0]!=0).mean()),
      'lane_top3_pct':(100*(a[:,:,None]==np.arange(6)).any(1).mean(0)).tolist(),
      'outer_any_top3_pct':float(100*(a>=3).any(1).mean()),
      'outer_win_pct':float(100*(a[:,0]>=3).mean()),
      'mean_trifecta_yen':float(b.mean()),'median_trifecta_yen':float(np.median(b)),
      'p90_trifecta_yen':float(np.quantile(b,.9)),'odds100plus_pct':float(100*(b>=10000).mean())}
def venue_cohort(idx):
    return {'all':venue_profile(idx),'venues':{str(v):venue_profile(idx[venues[idx]==v]) for v in sorted(set(venues[idx]))},
      'monthly':{m:{str(v):venue_profile(idx[(venues[idx]==v)&np.char.startswith(dates[idx],m)]) for v in sorted(set(venues[idx][np.char.startswith(dates[idx],m)]))} for m in sorted(set(d[:7] for d in dates[idx]))}}
volatility={'research_only':True,'test_from':'2026-08-01','test_through':str(max(dates[test])),
  'all_eligible':venue_cohort(allidx),'common':venue_cohort(ii),
  'limitations':['Complete entry and single winning payout records only; excludes incomplete or ambiguous races','Venue statistics are descriptive and do not demonstrate forecast profitability','Payouts are finalized, not pre-deadline odds']}
Path('direct-exclusion-venue-volatility.json').write_text(json.dumps(volatility,ensure_ascii=False,indent=2))

for name,features,joint in [('X_binary_entry',X.shape[2]-12,False),('X_binary_relative',X.shape[2],False),('X_joint_entry',X.shape[2]-12,True),('X_joint_relative',X.shape[2],True)]:
    w=fit_joint(features) if joint else fit_binary(features)
    scores=X[:,:,:features]@w
    if joint:
        ss=scores@inc.T;probability=np.exp(ss-logsumexp(ss,axis=1,keepdims=True))
    else:probability=expit(scores)
    r={}
    for k in (1,2,3):
        if joint:p=probability@events[k]
        else:p=probability[:,c[k]].sum(2)
        r[str(k)]={'all_eligible':describe(k,allidx,p[allidx],joint or k==1),'common':describe(k,ii,p[ii],joint or k==1)}
    report['models'][name]=r
for field in ('t_A_current14','t_G_independent_positions','t_H_ensemble'):
    q=z[field][zi].astype(float);q/=q.sum(1,keepdims=True)
    report['models'][field[2:]+'_frozen']={str(k):{'common':describe(k,ii,q@frozen_events[k],True)} for k in (1,2,3)}
Path('direct-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={'train_n':report['train_n'],'test_n':report['test_n'],'common_n':report['common_n'],'models':{m:{k:{g:{key:val for key,val in t.items() if key not in ('monthly','venue')} for g,t in v.items()} for k,v in a.items()} for m,a in report['models'].items()}}
Path('direct-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({'train_n':report['train_n'],'test_n':report['test_n'],'common_n':report['common_n'],'models':{m:{k:v['common']['success_pct'] for k,v in a.items()} for m,a in report['models'].items()}}))
