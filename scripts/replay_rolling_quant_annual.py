"""Chronological V3-style challenger. Frozen V3 and production are untouched.
Final odds results are a separate post-close diagnostic, not a live backtest.
"""
import argparse, gzip, hashlib, io, json
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from model.archives import program, results, text, validate
from model.runtime import features, KEYS, ORDERS, GROUP
from scripts.replay_three_models import archive_pair, cutoff_map, qfrom, live_inputs

RULES=[(name,cap,ev) for name in ("base","global","venue_shrink") for cap in (8,15,30) for ev in (.9,1.,1.1,1.2)]
RKEYS=[f"{n}:{c}:{e}" for n,c,e in RULES]
OI=np.array(ORDERS)-1
def soft(a):
    a=np.exp(a-a.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)
def fit(X,Y,penalty):
    n,_,f=X.shape;out=[]
    for k in range(3):
        mask=np.ones((n,6),bool)
        for i in range(k):mask[np.arange(n),Y[:,i]]=False
        yy=Y[:,k]
        def fun(w):
            z=np.einsum("nlf,f->nl",X,w);z=np.where(mask,z,-1e9);p=soft(z)
            loss=-np.log(np.maximum(p[np.arange(n),yy],1e-15)).mean()+penalty*np.dot(w,w)
            p[np.arange(n),yy]-=1
            return loss,np.einsum("nl,nlf->f",p,X)/n+2*penalty*w
        opt=minimize(fun,np.zeros(f),jac=True,method="L-BFGS-B",options={"maxiter":80})
        if not np.isfinite(opt.x).all():raise ValueError("invalid fit")
        out.append(opt.x)
    return np.array(out)
def prob(X,W):
    s=np.exp(np.clip(X@W.T,-30,30))
    a,b,c=OI.T
    pp=s[a,0]/s[:,0].sum()*s[b,1]/(s[:,1].sum()-s[a,1])*s[c,2]/(s[:,2].sum()-s[a,2]-s[b,2])
    return pp@GROUP
def final_odds(root,d):
    p=root/(str(d)+".json.gz");m=root/(str(d)+".manifest.json")
    if not p.exists() or not m.exists():return {}
    raw=p.read_bytes();meta=json.loads(m.read_text())
    if meta.get("date")!=str(d) or hashlib.sha256(raw).hexdigest()!=meta["sha256"]:raise ValueError("odds hash mismatch")
    rows=json.loads(gzip.decompress(raw))["races"];out={};seen=set()
    assert len(rows)==meta["saved_races"]
    for r in rows:
        k=(r["venue"],r["race"])
        assert k not in seen and r["date"]==str(d);seen.add(k)
        obs=[]
        for o in r.get("series",{}).get("trio",{}).get("observations",[]):
            z=o.get("odds",{})
            if o.get("final") is True and set(z)==set(KEYS) and all(type(v) in (int,float) and np.isfinite(v) and v>0 for v in z.values()):
                obs.append(z)
        if obs and all(o==obs[0] for o in obs):out[k]=np.array([obs[0][k] for k in KEYS])
    return out
def fit_cal(rows,dim):
    # Each historical row was predicted by a model frozen before its own date.
    prior=np.array([.5,.1,.3,.1] if dim==4 else [.5,.1,.4])
    def blend(rr,center,penalty):
        if not rr:return center.copy()
        F=np.array([r[2] for r in rr]);y=np.array([r[3] for r in rr]);ii=np.arange(len(rr))
        def fun(w):
            p=soft(F@w);loss=-np.log(np.maximum(p[ii,y],1e-15)).sum()+penalty*np.sum((w-center)**2)
            p[ii,y]-=1
            return loss,np.einsum("ij,ijk->k",p,F)+2*penalty*(w-center)
        return minimize(fun,center,jac=True,bounds=[(0,3)]*dim,method="L-BFGS-B").x
    global_w=blend(rows,prior,10);local={}
    for v in range(1,25):
        rr=[r for r in rows if r[1]==v]
        local[v]=blend(rr,global_w,60) if len(rr)>=15 else global_w.copy()
    return global_w,local
def choices(qs,a,ratio,y,pay):
    out={}
    for name,cap,ev in RULES:
        q=qs[name];e=q*a*ratio;valid=(a>=1.1)&(a<=cap)&(q>=.06)
        j=int(np.argmax(np.where(valid,e,-1))) if valid.any() else int(q.argmax())
        passed=bool(valid[j] and e[j]>=ev)
        out[f"{name}:{cap}:{ev}"]=[KEYS[j],passed,int(pay if passed and j==y else 0),float(q[j]),float(a[j]),float(e[j])]
    return out
def stats(z):
    n,p,h,m=z
    return dict(n=n,stake=100*n,paid=p,hits=h,roi=p/n if n else None,roi_without_max=(p-m)/n if n else None)
def run(a):
    hist=defaultdict(lambda:deque(maxlen=20));training=deque();cal=defaultdict(deque)
    weights=None;models=[];coverage=Counter();monthly=defaultdict(Counter);totals=defaultdict(lambda:[0,0,0,0]);missing=[]
    def add(mode,rule,d,v,p):
        for scope in ("all",str(d)[:7],"venue:"+str(v)):
            z=totals[mode,rule,scope];z[0]+=1;z[1]+=p;z[2]+=p>0;z[3]=max(z[3],p)
    def count(k,d):
        coverage[k]+=1;monthly[str(d)[:7]][k]+=1
    start=date(2026,1,1)
    with a.ledger.open("wb") as target:
        with gzip.GzipFile(filename="",fileobj=target,mode="wb",mtime=0) as gz,io.TextIOWrapper(gz,encoding="utf-8",newline="\n") as out:
            for i in range((a.end-start).days+1):
                d=start+timedelta(days=i)
                bp=a.raw/str(d)/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
                # Monthly refits, all training rows strictly earlier dates.
                if weights is None or d.day==1:
                    while training and training[0][0]<d-timedelta(days=90):training.popleft()
                    rr=list(training)
                    if len(rr)>=1000 and i>=28:
                        assert max(x[0] for x in rr)<d
                        X=np.array([x[2] for x in rr]);Y=np.array([x[3] for x in rr]);V=np.array([x[1] for x in rr])
                        wg=fit(X,Y,.005);local={}
                        for v in range(1,25):
                            mask=V==v;local[v]=fit(X[mask],Y[mask],.015) if mask.sum()>=100 else wg.copy()
                        weights=(wg,local)
                        models.append(dict(effective=str(d),trained_from=str(rr[0][0]),trained_through=str(rr[-1][0]),samples=len(rr),global_weights=wg.tolist(),local_weights={str(v):w.tolist() for v,w in local.items()}))
                if not bp.exists() or not kp.exists():missing.append(str(d));continue
                source=text(bp);pp=program(source);actual=results(text(kp))
                paired=archive_pair(a.public,d,cutoff_map(source))
                _,live_pair,_=live_inputs(a.live,d);paired.update(live_pair)
                finals=final_odds(a.odds,d)
                # Refit calibration weekly from archived prior predictions only.
                if i%7==0 or i==0:
                    calibrators={}
                    for mode,dim in (("paired",4),("final_reference",3)):
                        q=cal[mode]
                        while q and q[0][0]<d-timedelta(days=28):q.popleft()
                        assert all(x[0]<d for x in q)
                        blend=fit_cal(list(q),dim)
                        if mode=="paired" and len(q)>=50:
                            xx=np.array([x[4] for x in q]);yy=np.array([x[5] for x in q])
                            beta=np.linalg.solve(xx.T@xx+10*np.eye(3),xx.T@yy)
                        else:beta=np.array([1.,0.,0.])
                        calibrators[mode]=(blend,beta,len(q))
                pending=[];hp=[];cp=defaultdict(list)
                for (v,r),b in sorted(pp.items()):
                    count("program_races",d)
                    lanes,pay,_=actual.get((v,r),({}, {}, ""))
                    rec=dict(date=str(d),venue=v,race=r,model_date=models[-1]["effective"] if weights else None,base=None,paired=None,final_reference=None)
                    if validate(b,lanes,pay)!="分析対象":
                        count("result_or_entry_excluded",d);rec["status"]="result_or_entry_excluded"
                        out.write(json.dumps(rec)+"\n");continue
                    b0={k:(x[0],*x[2:]) for k,x in b.items()}
                    X=features(b0,v,hist)[0];Y=np.array(sorted(lanes,key=lambda k:lanes[k][1])[:3])-1
                    win,payout=next(iter(pay["３連複"].items()));y=KEYS.index("-".join(map(str,win)))
                    pending.append((d,v,X,Y))
                    for t in b:hp.append(((v,b[t][0]),(t,lanes[t][1],lanes[t][2],lanes[t][3])))
                    rec.update(winner=KEYS[y],payout=payout,status="warmup" if weights is None else "computed")
                    if weights is None:
                        count("warmup",d);out.write(json.dumps(rec)+"\n");continue
                    wg,wl=weights;base=prob(X,wg);local=prob(X,wl[v]);j=int(base.argmax())
                    rec["base"]=KEYS[j];count("base_computed",d);add("odds_free","top1",d,v,payout if j==y else 0)
                    for mode in ("paired","final_reference"):
                        if mode=="paired":
                            p=paired.get((v,r))
                            if p is None:continue
                            od,_,gap,t=p
                            market,p3=qfrom(od,p[1]);F=np.log(np.maximum(np.stack([base,local,market,p3],1),1e-12))
                            rx=np.stack([np.ones(20),np.log(od),np.log(np.maximum(p3,1e-12)/np.maximum(market,1e-12))],1)
                            rec["paired_observed_at"]=t.isoformat();rec["paired_gap"]=float(gap)
                        else:
                            od=finals.get((v,r))
                            if od is None or abs(od[y]*100-payout)>1.01:continue
                            market=1/od;market/=market.sum();F=np.log(np.maximum(np.stack([base,local,market],1),1e-12))
                            rx=np.stack([np.ones(20),np.log(od),np.zeros(20)],1)
                        (g,l),beta,n=calibrators[mode]
                        ratio=np.clip(rx@beta,.35,1.5) if mode=="paired" else np.ones(20)
                        qs={"base":base,"global":soft(F@g),"venue_shrink":soft(F@l[v])}
                        candidates=choices(qs,od,ratio,y,payout)
                        assert len(candidates)==36
                        rec[mode]=candidates
                        count(mode+"_computed",d)
                        for rule,item in candidates.items():
                            if item[1]:add(mode,rule,d,v,item[2])
                        cp[mode].append((d,v,F,y,rx[y],float(np.clip(payout/100/od[y],.1,3))))
                    out.write(json.dumps(rec,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
                # Current day's outcomes enter history only after all races are processed.
                training.extend(pending)
                for k,x in hp:hist[k].append(x)
                for mode,items in cp.items():cal[mode].extend(items)
    j=dict(research_only=True,first=str(start),last=str(a.end),coverage=dict(coverage),monthly_coverage={k:dict(v) for k,v in monthly.items()},missing_days=missing,
           models=models,results={"|".join(k):stats(z) for k,z in totals.items()},
           limitations=["New V3-style rolling challenger, not original V3 weights or identical five-family forecasts.",
                        "Monthly refits on prior 90 days, 28-day minimum warmup; weekly calibration using prior 28 days of historical model outputs.",
                        "Paired 9-12 minute sources and final odds are separate. FINAL odds are post-close information, never prospective evidence.",
                        "Final reference uses trio odds only and no 3t market factor or payout adjustment; not identical V3.",
                        "All virtual research; no live use. No unseen holdout claim."])
    a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(j["coverage"]))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","odds","public","live","ledger","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=date.fromisoformat,required=True);run(p.parse_args())
