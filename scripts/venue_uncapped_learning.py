"""Bounded retrospective model/venue experiments; no live predictions or purchases."""
import argparse,collections,csv,itertools,json,math,re,unicodedata
from pathlib import Path
import numpy as np
GRID=(0.,.25,.5,1.,1.5)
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
def candidate_predictions(prob,y,days,venue):
    n,c=prob.shape
    out=np.empty((n,len(GRID)),dtype=np.int16)
    out[:]=prob.argmax(1)[:,None]
    for month in sorted(set(x[:7] for x in days)):
        train=days<month+"-01";test=np.char.startswith(days,month)
        if not train.any():continue
        global_freq=(np.bincount(y[train],minlength=c)+1)/(train.sum()+c)
        for v in range(1,25):
            tr=train&(venue==v);te=test&(venue==v)
            if not te.any():continue
            local=(np.bincount(y[tr],minlength=c)+200*global_freq)/(tr.sum()+200)
            ratio=np.clip(local/global_freq,.5,2.)
            for j,a in enumerate(GRID):
                out[te,j]=(prob[te]*ratio**a).argmax(1)
    return out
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
    report={"research_only":True,"selection_objective":"uncapped_return_with_non_decreasing_hit_rate","grid":list(GRID),"archive_n":len(keys),"models":{}}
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
        pred=candidate_predictions(pp,yy,dd,vv);hit=pred==yy[:,None]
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
        def comp(mask):
            return {"original":metrics(hit[:,0],paid,mask,cap),"national":metrics(hit[:,global_choice],paid,mask,cap),"venue":metrics(fitted,paid,mask,cap)}
        out=comp(test)
        report["models"][name]={"verified_n":int(valid.sum()),"unresolved":int((~valid).sum()),"payout_cap_from_july":cap,"national_coefficient":GRID[global_choice],"round1_aug":{str(a):metrics(hit[:,i],paid,aug,cap) for i,a in enumerate(GRID)},"round2_sep":comp(sep),"holdout":out,"holdout_monthly":{m:comp(test&np.char.startswith(dd,m)) for m in sorted(set(d[:7] for d in dd[test]))},"venues":{str(v):{**local_choices[str(v)],"holdout":comp(test&(vv==v))} for v in range(1,25)},"promotion":False}
    report["limitations"]=["Only frozen archived A-H ordered and A-I unordered probabilities, July onward. Jan-Jun training cannot be evaluated as out-of-sample by these models. Other production modes require separate verified histories.","Finite grid predeclared; August selection, September confirmation, October-December historical holdout, no tuning on holdout. Earlier dates only used for monthly venue frequency updates. Prior research has already inspected this interval; fresh prospective validation still required.","Fixed one-point virtual settlement for each method, no race selection, no odds input, no stake changes. All payouts included in selection and confirmation; July payout cap and maximum payout share are reported only for risk diagnostics, never as rejection criteria. Archived exhibition timing not individually established.","No production promotion or guaranteed positive return."]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"models":{k:{"holdout":v["holdout"],"national_coefficient":v["national_coefficient"]} for k,v in report["models"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prob","annual","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
