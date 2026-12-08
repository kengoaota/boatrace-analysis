"""Consensus and venue calibration of existing X models. Research only."""
import json,runpy,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import ORD
# Existing audit did not persist candidate-level probabilities. Reuse its exact
# feature generation and fitting once; persist derived predictions for reuse.
g=runpy.run_path(str(Path(__file__).with_name("context_exclusion_audit.py")))
models=g["models"]; keys=g["keys"]; days=g["days"]; venues=g["venues"]
dev=g["dev"];test=g["test"];actual=g["actual"];N=g["N"]
inc=g["inc"];truth=g["truth"];events=g["events"];truth_events=g["truth_events"]
z=g["z"];mapping=g["mapping"]
names=list(models);ids=np.arange(N)
assert int(test.sum())==9795 and int(dev.sum())==4553
assert max(days[dev])<min(days[test])
mean=np.mean([models[m] for m in names],axis=0)
def calibrate_venue(p):
    # Fit September only. Shrink venue-specific offsets toward zero.
    v=venues-1; logp=np.log(p.clip(1e-15))
    idx=np.flatnonzero(dev);ii=np.arange(len(idx))
    def obj(w):
        w=w.reshape(25,6);s=logp[idx]+(w[0]+w[v[idx]+1])@inc.T
        lp=s-logsumexp(s,axis=1,keepdims=True);r=np.exp(lp)
        r[ii,truth[idx]]-=1
        b=r@inc/len(idx);grad=np.zeros_like(w)
        grad[0]=b.sum(0);np.add.at(grad,v[idx]+1,b)
        penalty=np.full_like(w,.008);penalty[0]=.002
        return float(-lp[ii,truth[idx]].mean()+np.sum(penalty*w*w)),(grad+2*penalty*w).ravel()
    fit=minimize(obj,np.zeros(150),jac=True,method="L-BFGS-B",options={"maxiter":200})
    assert fit.success,fit.message
    w=fit.x.reshape(25,6);s=logp+(w[0]+w[v+1])@inc.T
    p=np.exp(s-logsumexp(s,axis=1,keepdims=True));assert np.allclose(p.sum(1),1)
    return p
venue_cal=calibrate_venue(mean)
def stats(hit,mask,conf=None):
    n=int(mask.sum())
    if not n:return {"n":0,"success":0,"success_pct":None}
    out={"n":n,"success":int(hit[mask].sum()),"success_pct":float(100*hit[mask].mean()),"coverage_pct":float(100*n/test.sum())}
    if conf is not None:
        out["mean_confidence_pct"]=float(100*conf[mask].mean())
        out["brier"]=float(np.mean((conf[mask]-hit[mask])**2))
    return out
report={"research_only":True,"virtual_only":True,"production_eligible":False,
"source":"context_exclusion_audit.py","selection_n":int(dev.sum()),"test_n":int(test.sum()),
"test_dates":[str(min(days[test])),str(max(days[test]))],
"limitations":["Five related methods share frozen G reference; agreement is not independent evidence",
"Venue calibration fit September only; Oct-Dec has been used in earlier research and is not untouched prospective evidence",
"Historical exhibition timestamps not individually verified",
"Agreement subgroups are descriptive; all-race results retained",
"Position-specific diagnostics reweight frozen G conditional order; not a separately trained position model",
"No real wagering, payout analysis or production changes"],"exclusion":{},"position":{}}
saved={}
for k,e in events.items():
    p=np.stack([models[m]@e for m in names],axis=1)
    picks=p.argmax(2);votes=np.eye(p.shape[2],dtype=int)[picks].sum(1)
    pm=mean@e;pc=venue_cal@e
    # Predetermined tie-break by mean probability, not outcome.
    vote_pick=(votes+pm/2).argmax(1)
    agree=votes[ids,vote_pick];hit=truth_events[k][ids,vote_pick]
    mp=pm.argmax(1);cp=pc.argmax(1);ghit=truth_events[k][ids,picks[:,0]]
    methods={"G_reference":(picks[:,0],p[ids,0,picks[:,0]]),"majority_vote":(vote_pick,None),
             "mean_probability":(mp,pm[ids,mp]),"venue_calibrated_mean":(cp,pc[ids,cp])}
    result={}
    for m,(pick,conf) in methods.items():
        h=truth_events[k][ids,pick]
        result[m]={"all":stats(h,test,conf),
                   "monthly":{d:stats(h,test&np.char.startswith(days,d),conf) for d in ("2026-10","2026-11","2026-12")},
                   "venue":{str(v):stats(h,test&(venues==v),conf) for v in sorted(set(venues[test]))}}
    result["agreement"]={str(a):stats(hit,test&(agree==a)) for a in range(1,len(names)+1)}
    result["agreement_at_least"]={str(a):stats(hit,test&(agree>=a)) for a in (3,4,5)}
    result["disagreement_vs_G"]={s:{"vote":stats(hit,test&b),"G":stats(ghit,test&b)} for s,b in
        [("same_pick",vote_pick==picks[:,0]),("different_pick",vote_pick!=picks[:,0])]}
    result["agreement_by_venue"]={str(v):{str(a):stats(hit,test&(venues==v)&(agree==a)) for a in range(1,6)} for v in sorted(set(venues[test]))}
    conf=pc[ids,cp];h=truth_events[k][ids,cp]
    result["calibrated_confidence_bins"]=[{"lo":lo,"hi":min(hi,1),**stats(h,test&(conf>=lo)&(conf<hi),conf)} for lo,hi in [(0,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.000001)]]
    report["exclusion"][str(k)]=result
    saved["picks"+str(k)]=picks[test];saved["vote"+str(k)]=vote_pick[test];saved["agree"+str(k)]=agree[test]
    if k==1:
        # Descriptive disagreement diagnostics: coverage, relative history,
        # exhibition speed, and the lane distribution of each selected boat.
        R,O,E=g["R"],g["O"],g["E"];dp=vote_pick!=picks[:,0]
        report["disagreement_features"]={}
        for name,b in [("agree_G",~dp),("disagree_G",dp)]:
            mask=test&b
            if not mask.any():continue
            report["disagreement_features"][name]={"n":int(mask.sum()),
                "vote_lane_counts":np.bincount(vote_pick[mask],minlength=6).tolist(),
                "G_lane_counts":np.bincount(picks[mask,0],minlength=6).tolist(),
                "vote_prior_14d_centered_outside_rate":float(R[ids,vote_pick,1][mask].mean()),
                "G_prior_14d_centered_outside_rate":float(R[ids,picks[:,0],1][mask].mean()),
                "vote_pair_history_mean":float(O[ids,vote_pick,3][mask].mean()),
                "G_pair_history_mean":float(O[ids,picks[:,0],3][mask].mean()),
                "vote_exhibition_time_gap":float(E[ids,vote_pick,0][mask].mean()),
                "G_exhibition_time_gap":float(E[ids,picks[:,0],0][mask].mean())}
# Reweight legal ordered outcomes by absent-set distribution; conditional order
# probabilities stay frozen, and no incompatible combinations are introduced.
q3t=z["t_G_independent_positions"].astype(float);q3t/=q3t.sum(1,keepdims=True)
base=q3t@mapping;group=mapping.argmax(1)
assert np.all(mapping.sum(1)==1) and np.all(base>0)
order_models={"G_reference":q3t}
for name,p in [("mean_probability",mean),("venue_calibrated_mean",venue_cal)]:
    o=q3t*(p/base)[:,group];o/=o.sum(1,keepdims=True);order_models[name]=o
for position in range(3):
    event=(np.asarray(ORD)[:,position,None]!=np.arange(6)).astype(float)
    r={}
    for name,p in order_models.items():
        pr=p@event;pick=pr.argmax(1);h=pick!=actual[:,position];conf=pr[ids,pick]
        r[name]={"all":stats(h,test,conf),"venue":{str(v):stats(h,test&(venues==v),conf) for v in sorted(set(venues[test]))}}
    r["fixed_lane6"]={"all":stats(actual[:,position]!=5,test)}
    report["position"][str(position+1)]=r
report["joint_logloss"]={m:float(-np.log(p[ids,truth][test].clip(1e-15)).mean()) for m,p in {**models,"mean_probability":mean,"venue_calibrated_mean":venue_cal}.items()}
Path("consensus-exclusion-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,"exclusion":{k:{m:({x:y for x,y in a.items() if x not in ("monthly","venue")} if m in ("G_reference","majority_vote","mean_probability","venue_calibrated_mean") else a) for m,a in b.items() if m!="agreement_by_venue"} for k,b in report["exclusion"].items()},"position":{k:{m:a["all"] for m,a in v.items()} for k,v in report["position"].items()}}
Path("consensus-exclusion-summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
np.savez_compressed("consensus-exclusion-probabilities.npz",keys=np.asarray(keys,str),truth=truth,**{m:p.astype(np.float32) for m,p in {**models,"mean_probability":mean,"venue_calibrated_mean":venue_cal}.items()})
print(json.dumps({"test_n":report["test_n"],"exclusion":{k:{m:a["all"] for m,a in v.items() if m in ("G_reference","majority_vote","mean_probability","venue_calibrated_mean")} for k,v in report["exclusion"].items()},"agreement":report["exclusion"]["1"]["agreement"],"joint_logloss":report["joint_logloss"]},ensure_ascii=False))
