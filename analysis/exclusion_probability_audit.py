"""Research-only exclusion diagnostics; frozen probability artifact; no wagering."""
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from annual_order_audit import ORD

z=np.load(sys.argv[1],allow_pickle=False)
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
assert len(keys)==len(set(keys))==24078
dates=np.array([k[0] for k in keys]); venues=np.array([k[1] for k in keys])
orders=np.asarray(ORD,dtype=int)
assert orders.shape==(120,3) and set(orders.flatten())==set(range(6))
truth=z['truth3t'].astype(int)
actual=orders[truth]
absent=~(actual[:,:,None]==np.arange(6)).any(1)
order_absent=~(orders[:,:,None]==np.arange(6)).any(1)
months=sorted(set(d[:7] for d in dates))
comb={k:np.array(list(combinations(range(6),k))) for k in (1,2,3)}
event={k:order_absent[:,c].all(2).astype(float) for k,c in comb.items()}
actual_event={k:absent[:,c].all(2) for k,c in comb.items()}
N=len(keys); mask=dates>=months[1]+'-01'
assert mask.sum()==19210
def stats(pick,k,idx,probs=None):
    a=actual_event[k][idx,pick[idx]]
    r={'n':len(idx),'success':int(a.sum()),'success_pct':float(100*a.mean()),'miss_pct':float(100*(~a).mean())}
    if probs is not None:
        p=probs[idx]
        r['mean_predicted_success_pct']=float(100*p.mean())
        r['brier']=float(np.mean((p-a)**2))
    return r
def group(pick,k,probs=None):
    return {'all':stats(pick,k,np.flatnonzero(mask),probs),
            'monthly':{m:stats(pick,k,np.flatnonzero(np.char.startswith(dates,m)),probs) for m in months[1:]},
            'venue':{str(v):stats(pick,k,np.flatnonzero(mask&(venues==v)),probs) for v in sorted(set(venues[mask]))}}
report={'research_only':True,'virtual_only':True,'production_eligible':False,
        'source_run':47856977906,'cohort':N,'evaluation_n':int(mask.sum()),'months':months[1:],
        'policy':'Jan-Jun frozen model training; July initial calibration; rolling past-month-only fit; no odds or payouts',
        'limitations':['Historical exhibition timing not independently proven for all races','This is exclusion probability diagnostic, not a new raw-feature model or profitability test','Same historical sample already used for prior research; prospective validation still required'],
        'baseline':{},'models':{}}
for k,c in comb.items():
    fixed=np.full(N,len(c)-1,dtype=int)
    choice=np.zeros(N,dtype=int); prob=np.full(N,np.nan)
    for m in months[1:]:
        tr=dates<m+'-01'; te=np.char.startswith(dates,m)
        assert max(dates[tr])<min(dates[te])
        global_p=actual_event[k][tr].mean(0)
        for v in sorted(set(venues[te])):
            a=tr&(venues==v); b=te&(venues==v)
            smooth=(actual_event[k][a].sum(0)+100*global_p)/(a.sum()+100)
            choice[b]=smooth.argmax();prob[b]=smooth.max()
    report['baseline'][str(k)]={'fixed_outer_lanes':group(fixed,k),'rolling_venue_frequency':group(choice,k,prob)}
for field in z.files:
    if not field.startswith('t_'):continue
    q=z[field].astype(float)
    assert q.shape==(N,120) and np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1,atol=1e-5)
    q=q/q.sum(1,keepdims=True)
    out={}
    # Fit exclusion independently using marginal absence, lane and venue indicator.
    marginal=q@event[1]
    logit=np.log(np.clip(marginal,1e-6,1-1e-6)/np.clip(1-marginal,1e-6,1))
    lane=np.tile(np.eye(6),(N,1))
    vv=np.repeat(venues,6)
    X=np.column_stack([np.ones(N*6),logit.ravel(),lane,np.eye(24)[vv-1]])
    y=absent.ravel().astype(float)
    calibrated=np.full((N,6),np.nan)
    for m in months[1:]:
        tr=dates<m+'-01';te=np.char.startswith(dates,m); ix=np.repeat(tr,6)
        xx=X[ix];yy=y[ix]
        def objective(beta):
            s=xx@beta;p=expit(s)
            return float(np.mean(np.logaddexp(0,s)-yy*s)+.001*np.dot(beta,beta)),xx.T@(p-yy)/len(yy)+.002*beta
        start=np.zeros(X.shape[1]);start[1]=1
        fit=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':150})
        if not fit.success:raise RuntimeError(str(fit.message))
        calibrated[te]=expit(X[np.repeat(te,6)]@fit.x).reshape(-1,6)
    assert np.isfinite(calibrated[mask]).all()
    for k,c in comb.items():
        p=q@event[k];joint=p.argmax(1)
        # Marginal model ranking only: products are NOT treated as joint probability.
        mc=calibrated[:,c].sum(2);ranked=np.nan_to_num(mc,nan=-1).argmax(1)
        out[str(k)]={'joint_absence':group(joint,k,p[np.arange(N),joint]),'independent_calibrated_rank':group(ranked,k)}
    report['models'][field[2:]]=out
Path('exclusion-probability-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={'evaluation_n':report['evaluation_n'],'baseline':{k:{r:v['all'] for r,v in x.items()} for k,x in report['baseline'].items()},'models':{m:{k:{r:v['all'] for r,v in x.items()} for k,x in a.items()} for m,a in report['models'].items()}}
Path('exclusion-probability-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False))
