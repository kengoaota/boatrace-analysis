"""Bounded retrospective model/venue experiments; no live predictions or purchases."""
import argparse,collections,csv,itertools,json,math,re,unicodedata
from pathlib import Path
import numpy as np
GRID=(0.,.25,.5,.75,1.)
def key(r):return (r["day"],int(r["venue"]),int(r["race"]))
def norm(s):return unicodedata.normalize("NFKC",s).strip()
def metrics(h,p,mask,cap=None):
    n=int(mask.sum())
    if not n:return {"n":0,"hit_pct":None,"roi":None,"profit":None,"capped_roi":None,"max_payout_share_pct":None}
    paid=p[mask]*h[mask];total=int(paid.sum())
    return {"n":n,"hits":int(h[mask].sum()),"hit_pct":float(100*h[mask].mean()),"roi":total/n,"profit":total-100*n,"capped_roi":float(np.minimum(paid,cap).sum()/n) if cap is not None else None,"max_payout_share_pct":100*int(paid.max())/total if total else None}
def gain(h,p,mask,base,cap):
    # Uncapped return is the selection objective; hit rate must not decrease. Capped return is diagnostic only.
    x=metrics(h,p,mask,cap);y=metrics(base,p,mask,cap)
    if not x["n"]:return False
    return x["hits"]>=y["hits"] and x["roi"]>y["roi"]
def choose(h,p,mask,cap):
    if mask.sum()<100:return 0
    good=[i for i in range(1,len(GRID)) if gain(h[:,i],p,mask,h[:,0],cap)]
    return max(good,key=lambda i:(metrics(h[:,i],p,mask,cap)["roi"],-i),default=0)
def learn_weights(truth_prob,prior,strength):
    # Regularized mixture maximum likelihood: only earlier race outcomes.
    weights=prior.copy()
    for _ in range(60):
        r=truth_prob*weights
        counts=(r/r.sum(1,keepdims=True).clip(1e-15)).sum(0)
        new=(counts+strength*prior)/(len(truth_prob)+strength)
        if np.max(np.abs(new-weights))<1e-8:return new
        weights=new
    return weights
def build_mixture(probs,y,days,venues):
    # Shape: model, race, class. Keep unordered and ordered markets separate.
    m,n,k=probs.shape
    truth_prob=probs[:,np.arange(n),y].T
    equal=np.full(m,1/m);national=np.mean(probs,axis=0);local=national.copy()
    weights={}
    for month in sorted(set(x[:7] for x in days)):
        tr=days<month+"-01";te=np.char.startswith(days,month)
        if tr.sum()<500:continue
        g=learn_weights(truth_prob[tr],equal,200.)
        national[te]=np.tensordot(g,probs[:,te,:],axes=1)
        record={"national":g.tolist(),"venues":{}}
        for v in range(1,25):
            fit=tr&(venues==v);test=te&(venues==v)
            l=learn_weights(truth_prob[fit],g,200.) if fit.sum()>=100 else g
            if test.any():local[test]=np.tensordot(l,probs[:,test,:],axes=1)
            record["venues"][str(v)]={"prior_n":int(fit.sum()),"weights":l.tolist()}
        weights[month]=record
    return national,local,weights
def context_mixture(probs,y,days,venues,base,base_weights):
    # Observable context only: mean probability entropy and model disagreement.
    m,n,k=probs.shape
    mean=probs.mean(0)
    entropy=-(mean*np.log(mean.clip(1e-15))).sum(1)/np.log(k)
    disagreement=np.mean(np.abs(probs-mean[None,:,:]).sum(2),axis=0)
    tp=probs[:,np.arange(n),y].T
    result=base.copy();records={}
    for month,old in base_weights.items():
        train=days<month+"-01";test=np.char.startswith(days,month)
        # Boundaries learned from earlier dates only, not current month.
        e=float(np.median(entropy[train]));d=float(np.median(disagreement[train]))
        group=2*(entropy>e).astype(int)+(disagreement>d).astype(int)
        g=np.asarray(old["national"])
        rec={"entropy_cut":e,"disagreement_cut":d,"groups":{}}
        for j in range(4):
            tr=train&(group==j)
            gw=learn_weights(tp[tr],g,300.) if tr.sum()>=200 else g
            rr={"n":int(tr.sum()),"national_weights":gw.tolist(),"venues":{}}
            for v in range(1,25):
                tv=tr&(venues==v);te=test&(group==j)&(venues==v)
                oldv=np.asarray(old["venues"][str(v)]["weights"])
                prior=(gw+oldv)/2
                vw=learn_weights(tp[tv],prior,300.) if tv.sum()>=100 else prior
                if te.any():result[te]=np.tensordot(vw,probs[:,te,:],axes=1)
                rr["venues"][str(v)]={"n":int(tv.sum()),"weights":vw.tolist()}
            rec["groups"][str(j)]=rr
        records[month]=rec
    assert np.isfinite(result).all() and np.allclose(result.sum(1),1)
    return result,records
def main(a):
    z=np.load(a.prob,allow_pickle=False);keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    assert len(keys)==24078 and len(set(keys))==len(keys)
    days=np.array([k[0] for k in keys]);venue=np.array([k[1] for k in keys])
    assert min(days)>="2026-07-01"
    orders=[list(itertools.permutations(range(1,7),3)),list(itertools.combinations(range(1,7),3))]
    wins=collections.defaultdict(set)
    with (a.annual/"payouts.csv").open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            market=norm(r["market"])
            if market not in ("3連単","3連複"):continue
            k=key(r);s=norm(r["combination"]);nums=re.findall("[1-6]",s)
            if len(nums)!=3 or len(set(nums))!=3:continue
            o=tuple(map(int,nums));o=o if market=="3連単" else tuple(sorted(o))
            try:p=int(r["yen"].replace(",",""))
            except ValueError:continue
            if p>0:wins[k,market].add((o,p))
    report={"research_only":True,"selection_objective":"context_probability_mixture_comparison","mixtures":{},"grid":list(GRID),"archive_n":len(keys),"models":{}}
    mixtures={}
    for prefix in ("t_","f_"):
        names=sorted(k for k in z.files if k.startswith(prefix))
        y=z["truth3t" if prefix=="t_" else "truth3f"].astype(int)
        p=np.stack([z[k].astype(float) for k in names])
        assert np.isfinite(p).all() and (p>=0).all() and (p.sum(2)>0).all()
        p/=p.sum(2,keepdims=True)
        g,l,weights=build_mixture(p,y,days,venue)
        ctx,ctx_weights=context_mixture(p,y,days,venue,l,weights)
        mixtures[prefix]=(g,l,ctx)
        report["mixtures"][prefix]={"model_names":names,"monthly_weights":weights,"context_weights":ctx_weights}
    for name in sorted(z.files):
        if not name.startswith(("t_","f_")):continue
        t=name.startswith("t_");market="3連単" if t else "3連複";order=orders[0 if t else 1]
        y=z["truth3t" if t else "truth3f"].astype(int);prob=z[name].astype(float)
        assert prob.shape==(len(keys),len(order)) and np.isfinite(prob).all() and (prob>=0).all() and (prob.sum(1)>0).all()
        valid=np.array([len(wins[k,market])==1 and next(iter(wins[k,market]))[0]==order[y[i]] for i,k in enumerate(keys)])
        assert valid.sum()>23000,(market,int(valid.sum()))
        # Remove unresolved settlement before any fit, and use the same rows for all candidates.
        dd=days[valid];vv=venue[valid];yy=y[valid];pp=prob[valid]
        paid=np.array([next(iter(wins[k,market]))[1] for k,ok in zip(keys,valid) if ok],dtype=np.int64)
        g,l,ctx=mixtures[name[:2]]
        pp=pp/pp.sum(1,keepdims=True)
        # Compare original to local probability mixtures; fixed grid, one-point historical evaluation.
        old_pred=np.stack([((1-a)*pp+a*l[valid]).argmax(1) for a in GRID],axis=1)
        pred=np.stack([((1-a)*pp+a*ctx[valid]).argmax(1) for a in GRID],axis=1)
        hit=pred==yy[:,None]
        national_hit=g[valid].argmax(1)==yy
        july=dd<"2026-08-01";aug=(dd>="2026-08-01")&(dd<"2026-09-01");sep=(dd>="2026-09-01")&(dd<"2026-10-01");test=dd>="2026-10-01"
        cap=float(np.quantile(paid[july],.95))
        global_choice=choose(hit,paid,aug,cap)
        if global_choice and not gain(hit[:,global_choice],paid,sep,hit[:,0],cap):global_choice=0
        selected=np.zeros(len(yy),dtype=int);local_choices={}
        for v in range(1,25):
            av=aug&(vv==v);sv=sep&(vv==v)
            idx=choose(hit,paid,av,cap) if av.sum()>=100 else global_choice
            if idx and (sv.sum()<100 or not gain(hit[:,idx],paid,sv,hit[:,0],cap)):idx=0
            selected[vv==v]=idx
            local_choices[str(v)]={"aug_n":int(av.sum()),"sep_n":int(sv.sum()),"frozen_coefficient":GRID[idx]}
        fitted=hit[np.arange(len(yy)),selected]
        # Independently reproduce the previous method's frozen selection rule.
        oh=old_pred==yy[:,None]
        og=choose(oh,paid,aug,cap)
        if og and not gain(oh[:,og],paid,sep,oh[:,0],cap):og=0
        osel=np.zeros(len(yy),dtype=int)
        for v in range(1,25):
            av=aug&(vv==v);sv=sep&(vv==v)
            idx=choose(oh,paid,av,cap) if av.sum()>=100 else og
            if idx and (sv.sum()<100 or not gain(oh[:,idx],paid,sv,oh[:,0],cap)):idx=0
            osel[vv==v]=idx
        old_fitted=oh[np.arange(len(yy)),osel]
        def comp(mask):
            return {"original":metrics(hit[:,0],paid,mask,cap),"national":metrics(national_hit,paid,mask,cap),"uniform_venue_blend":metrics(hit[:,global_choice],paid,mask,cap),"venue":metrics(fitted,paid,mask,cap),"previous_venue_mixture":metrics(old_fitted,paid,mask,cap)}
        out=comp(test)
        out["predeclared_grid_diagnostic"]={str(a):metrics(hit[:,i],paid,test,cap) for i,a in enumerate(GRID)}
        report["models"][name]={"verified_n":int(valid.sum()),"unresolved":int((~valid).sum()),"diagnostic_payout_cap_from_july":cap,"national_coefficient":GRID[global_choice],"round1_aug":{str(a):metrics(hit[:,i],paid,aug,cap) for i,a in enumerate(GRID)},"round2_sep":comp(sep),"holdout":out,"holdout_monthly":{m:comp(test&np.char.startswith(dd,m)) for m in sorted(set(d[:7] for d in dd[test]))},"venues":{str(v):{**local_choices[str(v)],"holdout":comp(test&(vv==v))} for v in range(1,25)},"promotion":False}
    report["limitations"]=["Only frozen archived A-H ordered and A-I unordered probabilities, July onward. Jan-Jun training cannot be evaluated as out-of-sample by these models. Other production modes require separate verified histories.","Finite blend grid predeclared; August selection, September confirmation, October-December historical holdout, no tuning on holdout. Earlier dates only used for monthly regularized mixture weight updates and median context boundaries. Entropy and disagreement are prediction-only covariates. Previous venue mixture reproduced with identical selection rules. Grid diagnostics on holdout are exploratory only. Prior research has already inspected this interval; fresh prospective validation still required.","Fixed one-point virtual settlement for each method, no race selection, no odds input, no stake changes. All payouts included in selection and confirmation; July payout cap and maximum payout share are reported only for risk diagnostics, never as rejection criteria. Archived exhibition timing not individually established.","No production promotion or guaranteed positive return."]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"models":{k:{"holdout":v["holdout"],"national_coefficient":v["national_coefficient"]} for k,v in report["models"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prob","annual","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
