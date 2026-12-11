"""Retrospective exclusion-event probability reliability. No purchase or selection policy."""
import argparse,collections,itertools,json,gzip
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

SETS=np.array(list(itertools.combinations(range(1,7),3)))
ORD=np.array(list(itertools.permutations(range(1,7),3)))
INC=(SETS[:,:,None]==np.arange(1,7)).any(1).astype(float)
PAIRS=list(itertools.combinations(range(1,7),2))
PAIR=np.stack([INC[:,a-1]*INC[:,b-1] for a,b in PAIRS],axis=1)
MODELS=("G_reference","X_recent","X_opponents","X_exhibition","X_combined")
def key(r):return r["day"],int(r["venue"]),int(r["race"])
def normalize(q):
    assert q.ndim==2 and q.shape[1]==20 and np.isfinite(q).all() and (q>=0).all() and (q.sum(1)>0).all()
    return q/q.sum(1,keepdims=True)
def calibrate(logp,v,y,train,kind):
    x=logp[train];vv=v[train];t=y[train];ii=np.arange(len(t));n=len(t)
    # Coherent joint distribution: no independent marginal probability distortion.
    feat=np.column_stack([INC,PAIR]) if kind=="pair_venue" else INC
    usev=kind in ("lane_venue","pair_venue")
    dim=feat.shape[1];nb=25 if usev else 1
    pen=np.full((nb,dim),.02);pen[0]=.004
    if kind=="pair_venue":pen[:,6:]*=2
    def obj(z):
        temp=np.exp(z[0]);w=z[1:].reshape(nb,dim)
        score=temp*x+w[0]@feat.T
        if usev:score+=w[vv]@feat.T
        lp=score-logsumexp(score,axis=1,keepdims=True)
        r=np.exp(lp);r[ii,t]-=1
        g=r@feat/n;grad=np.zeros_like(w);grad[0]=g.sum(0)
        if usev:np.add.at(grad,vv,g)
        return float(-lp[ii,t].mean()+.005*z[0]**2+(pen*w*w).sum()),np.r_[float((r*x).sum()*temp/n+.01*z[0]),(grad+2*pen*w).ravel()]
    if kind=="temperature":
        def tempobj(z):
            a=np.exp(z[0])*x;lp=a-logsumexp(a,axis=1,keepdims=True);r=np.exp(lp);r[ii,t]-=1
            return float(-lp[ii,t].mean()+.005*z[0]**2),np.array([(r*a).sum()/n+.01*z[0]])
        fit=minimize(tempobj,[0.],jac=True,bounds=[(-1.5,1.5)],method="L-BFGS-B")
        assert fit.success,fit.message
        return np.exp(fit.x[0])*logp
    fit=minimize(obj,np.zeros(1+nb*dim),jac=True,method="L-BFGS-B",bounds=[(-1.5,1.5)]+[(None,None)]*(nb*dim),options={"maxiter":300})
    assert fit.success,fit.message
    w=fit.x[1:].reshape(nb,dim);a=np.exp(fit.x[0])*logp+w[0]@feat.T
    if usev:a+=w[v]@feat.T
    return a
def stats(p,y):
    p=np.asarray(p).ravel();y=np.asarray(y).ravel()
    if not len(p):return {"n":0}
    return {"n":int(len(p)),"predicted_pct":float(100*p.mean()),"observed_pct":float(100*y.mean()),"brier":float(np.mean((p-y)**2)),"log_loss":float(-np.mean(y*np.log(p.clip(1e-12,1))+(1-y)*np.log((1-p).clip(1e-12,1))))}
def bands(p,y,edges):
    out={}
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(p>=lo)&((p<hi) if hi<1 else (p<=hi))
        out[f"{100*lo:.0f}-{100*hi:.0f}"]=stats(p[m],y[m])
    return out
def main(a):
    z=np.load(a.consensus,allow_pickle=False);g=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z["keys"],g["keys"])
    keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    assert len(keys)==len(set(keys))
    d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys]);truth=z["truth"].astype(int)
    assert np.array_equal(SETS[truth],np.array([sorted(set(range(1,7))-set(o)) for o in ORD[g["truth3t"].astype(int)]]))
    with gzip.open(a.axes,"rt") as f:rows=json.load(f)
    idx={k:i for i,k in enumerate(keys)}
    assert len(rows)==13500 and len({key(r) for r in rows})==13500
    use=np.array([idx[key(r)] for r in rows])
    p=normalize(np.mean([normalize(z[m].astype(float)) for m in MODELS],axis=0))
    logp=np.log(p.clip(1e-15));Y=INC[truth];J=PAIR[truth]
    # All calibration parameters fit on earlier calendar months only.
    methods=("raw","lane_venue","pair_venue","pair_venue_60d","pair_venue_90d")
    training_counts={}
    dates=d.astype("datetime64[D]")
    probs={name:np.full((len(use),20),np.nan) for name in methods}
    for month in sorted(set(x[:7] for x in d[use])):
        prev=d<month+"-01";dest=np.char.startswith(d[use],month)
        assert prev.sum()>=1000
        probs["raw"][dest]=p[use[dest]]
        training_counts[month]={}
        for name in methods[1:]:
            mask=prev.copy();kind=name
            if name.endswith(("60d","90d")):
                span=int(name.split("_")[-1][:-1])
                mask &= dates>=np.datetime64(month+"-01")-np.timedelta64(span,"D")
                kind="pair_venue"
            if mask.sum()<1000:
                training_counts[month][name]={"n":int(mask.sum()),"fallback":"expanding_prior"}
                mask=prev
            else:training_counts[month][name]={"n":int(mask.sum()),"fallback":None}
            a0=calibrate(logp,v,truth,mask,kind)[use[dest]]
            probs[name][dest]=np.exp(a0-logsumexp(a0,axis=1,keepdims=True))
    assert all(np.isfinite(q).all() and np.allclose(q.sum(1),1) for q in probs.values())
    yy=Y[use];jj=J[use];n=len(use);i=np.arange(n)
    # Preserve the original exclusion identities, rather than choosing a new pair.
    selected=np.array([r["variants"]["full_shrunk"]["excluded"] for r in rows],int)-1
    assert selected.shape==(n,2) and (selected>=0).all() and (selected<6).all() and (selected[:,0]!=selected[:,1]).all()
    pairidx=np.array([PAIRS.index(tuple(sorted(x+1))) for x in selected])
    # Stored order may not reflect confidence; rank only for diagnostics, using raw probabilities.
    rawm=probs["raw"]@INC
    swap=rawm[i,selected[:,0]]<rawm[i,selected[:,1]]
    selected[swap]=selected[swap][:,::-1]
    target=yy[i[:,None],selected];joint=jj[i,pairidx]
    edges=np.linspace(0,1,21)
    report={"research_only":True,"cohort":n,"calibration_training":"archived prior-month observations; raw five-model mean; no September-fitted venue ensemble","evaluation_period":[min(d[use].tolist()),max(d[use].tolist())],"methods":{},"limitations":["Fixed saved full_shrunk exclusion identities; raw mean is a reference distribution, not the exact live model. Ranking within the fixed pair is diagnostic only. Historical probability calibration on previously examined dates, not prospective. All six boat events and fifteen pair events retained; joint probabilities computed from the same twenty mutually exclusive outcomes, not a product assumption. No purchase recommendation, payout calculation or production change."]}
    report["training_counts"]=training_counts
    loss={};joint_loss={};pair_loss={};gap_groups={}
    # All groups defined once by uncorrected reference, identical across methods.
    fixedraw=rawm[i[:,None],selected];gap=np.abs(fixedraw[:,0]-fixedraw[:,1]);gap_edges=np.array([0,.1,.2,.3,.4,.5,1.000001])
    for name,q in probs.items():
        m=q@INC;j=q@PAIR
        assert np.allclose(m.sum(1),3) and np.allclose(j.sum(1),3)
        s=m[i[:,None],selected];t=j[i,pairidx]
        cond=np.divide(t,s[:,0],out=np.zeros_like(t),where=s[:,0]>1e-12)
        assert (t<=s.min(1)+1e-9).all()
        loss[name]=((m-yy)**2).mean(1)
        pair_loss[name]=((j-jj)**2).mean(1)
        joint_loss[name]=(t-joint)**2
        gap_groups[name]={}
        z0={"all_boats":stats(m,yy),"all_pairs":stats(j,jj),"fixed_pair_higher":stats(s[:,0],target[:,0]),"fixed_pair_lower":stats(s[:,1],target[:,1]),"fixed_pair_joint":stats(t,joint),"conditional_second_given_first":stats(cond[target[:,0]==1],target[target[:,0]==1,1]),"boat_probability_bands":bands(m,yy,edges),"higher_bands":bands(s[:,0],target[:,0],edges),"lower_bands":bands(s[:,1],target[:,1],edges),"joint_bands":bands(t,joint,edges),"by_venue":{},"by_lane":{},"monthly":{}}
        for vv in range(1,25):
            mask=v[use]==vv
            z0["by_venue"][str(vv)]={"all_boats":stats(m[mask],yy[mask]),"higher":stats(s[mask,0],target[mask,0]),"lower":stats(s[mask,1],target[mask,1]),"joint":stats(t[mask],joint[mask])}
        for l in range(6):z0["by_lane"][str(l+1)]=stats(m[:,l],yy[:,l])
        for mo in sorted(set(x[:7] for x in d[use])):
            mask=np.char.startswith(d[use],mo);z0["monthly"][mo]={"all_boats":stats(m[mask],yy[mask]),"all_pairs":stats(j[mask],jj[mask])}
        for lo,hi in zip(gap_edges[:-1],gap_edges[1:]):
            mask=(gap>=lo)&(gap<hi);k=f"{100*lo:.0f}-{100*hi:.0f}"
            gap_groups[name][k]={"races":int(mask.sum()),"higher":stats(s[mask,0],target[mask,0]),"lower":stats(s[mask,1],target[mask,1]),"joint":stats(t[mask],joint[mask])}
        z0["raw_gap_groups"]=gap_groups[name]
        report["methods"][name]=z0
    # Exact reproduction of the prior successful full-history model on the same cohort.
    assert abs(report["methods"]["raw"]["all_boats"]["brier"]-0.19188245690081507)<1e-10
    assert abs(report["methods"]["pair_venue"]["all_boats"]["brier"]-0.18943303485125262)<1e-7
    days=sorted(set(d[use]));rng=np.random.default_rng(20261212)
    draw=rng.integers(0,len(days),(4000,len(days)))
    report["paired_day_bootstrap"]={}
    for name in methods:
        if name=="raw":continue
        report["paired_day_bootstrap"][name]={}
        for baseline in ("raw","lane_venue","pair_venue"):
            if name==baseline:continue
            out={}
            for label,ls in (("individual",loss),("all_pairs",pair_loss),("fixed_joint",joint_loss)):
                delta=ls[name]-ls[baseline]
                a0=np.array([[int((d[use]==day).sum()),float(delta[d[use]==day].sum())] for day in days])
                boot=a0[draw].sum(1)
                out[label]={"delta":float(delta.mean()),"ci95":np.quantile(boot[:,1]/boot[:,0],[.025,.975]).tolist()}
            report["paired_day_bootstrap"][name][baseline]=out
    report["stability"]={}
    for name in methods[1:]:
        delta=loss[name]-loss["raw"]
        by_venue={str(vv):{"n":int((v[use]==vv).sum()),"delta":float(delta[v[use]==vv].mean())} for vv in range(1,25) if (v[use]==vv).any()}
        by_month={mo:{"n":int(np.char.startswith(d[use],mo).sum()),"delta":float(delta[np.char.startswith(d[use],mo)].mean())} for mo in sorted(set(x[:7] for x in d[use]))}
        report["stability"][name]={"venues_improved":sum(x["delta"]<0 for x in by_venue.values()),"venues_evaluated":len(by_venue),"months_improved":sum(x["delta"]<0 for x in by_month.values()),"months_evaluated":len(by_month),"venue_deltas":by_venue,"monthly_deltas":by_month}
    report["limitations"].append("Window comparison is retrospective and previously examined dates are not an untouched test set; gaps are descriptive groups fixed from the uncorrected reference. No selection rules or purchase outcomes.")
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"cohort":n,"methods":{k:{x:v[x] for x in ("all_boats","all_pairs","fixed_pair_higher","fixed_pair_lower","fixed_pair_joint")} for k,v in report["methods"].items()},"stability":{k:{"venues_improved":v["venues_improved"],"months_improved":v["months_improved"]} for k,v in report["stability"].items()},"paired_day_bootstrap":report["paired_day_bootstrap"]},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","axes","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
