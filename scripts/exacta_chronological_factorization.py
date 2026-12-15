"""Chronological exacta probability research: fixed-reference, ordered joint,
first/conditional-second, and unordered-pair/conditional-order factorization.
All variants declared before fitting. Research-only; no actual wagers."""
import argparse, collections, json, math
from pathlib import Path
from datetime import date
from itertools import combinations, permutations
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_program_reference_audit import checked_file, supplemental_file, accum, summarize
from model.archives import program, results, validate
from entry_market_reference_audit import fixed_models
from odds_trajectory_research import PAIRS, load

ORDER=list(permutations(range(6),2))
UNORDER=list(combinations(range(6),2))
I,J=np.array(ORDER).T
U,V=np.array(UNORDER).T
SECOND=np.array([[j for j in range(6) if i!=j] for i in range(6)])
PAIR_INDEX=np.array([UNORDER.index(tuple(sorted(x))) for x in ORDER])
DIR_INDEX=np.array([int(i>j) for i,j in ORDER])
L2=.01

def read_cohort(primary,supp,prior):
    features=[]; labels=[]; metadata=[]; fixed=[]; coverage=collections.Counter()
    for d,info in sorted(prior["archive_provenance"].items()):
        day=date.fromisoformat(d);source=info["source"]
        folder=(primary if source=="primary" else supp)/d
        try:
            if info["verification"]=="manifest_sha_and_venue":
                m=load(folder/"manifest.json")
                b=program(checked_file(folder,"B",day,m))
                k=results(checked_file(folder,"K",day,m))
                if {v for v,r in b}!=set(m["files"]["B"]["venues"]) or {v for v,r in k}!=set(m["files"]["K"]["venues"]):
                    raise ValueError("venue mismatch")
            else:
                bt,bsha=supplemental_file(folder,"B",day)
                kt,ksha=supplemental_file(folder,"K",day)
                if (bsha,ksha)!=(info["B_sha256"],info["K_sha256"]):raise ValueError("source digest changed")
                b,k=program(bt),results(kt)
                if not {v for v,r in k}<={v for v,r in b}:raise ValueError("venue mismatch")
        except (ValueError,KeyError,TypeError,OSError) as e:
            raise RuntimeError(f"Frozen source verification failed {d}: {e}") from e
        for (v,r),boats in sorted(b.items()):
            coverage["program_races"]+=1
            if (v,r) not in k:
                coverage["no_result"]+=1;continue
            lanes,pay,_=k[v,r]
            reason=validate(boats,lanes,pay)
            if reason!="分析対象":
                coverage["excluded/"+reason]+=1;continue
            data={i:(row[0],float(row[3])) for i,row in boats.items()}
            if any(not math.isfinite(x[1]) or not 0<=x[1]<=10 for x in data.values()):
                coverage["invalid_national_rate"]+=1;continue
            xs=[]
            for i in range(1,7):
                _,_,grade,n,local,motor,hull=boats[i]
                xs.append([*np.eye(6)[i-1],*[int(grade==g) for g in ("A1","A2","B1","B2")],
                           (n-5)/2,((local or n)-n)/2,int(local==0),
                           (motor-35)/20 if motor else 0,(hull-35)/20 if hull else 0,
                           int(motor==0),int(hull==0)])
            x=np.asarray(xs,dtype=np.float32)
            if not np.isfinite(x).all():raise ValueError("invalid feature")
            nats=x[:,10];relative=nats-nats.mean()
            x=np.column_stack((x,relative,x[:,0]*relative)).astype(np.float32)
            win,yen=next(iter(pay["２連単"].items()))
            label=ORDER.index((win[0]-1,win[1]-1))
            features.append(x);labels.append(label);metadata.append((d,v,int(yen)))
            fixed.append([fixed_models(data)["lane_national"][p] for p in PAIRS])
            coverage["valid_races"]+=1
    if coverage["valid_races"]!=prior["coverage"]["all"]["valid_races"]:
        raise RuntimeError(f"Frozen cohort count mismatch: {coverage['valid_races']}")
    return np.asarray(features),np.asarray(labels),metadata,np.asarray(fixed),dict(coverage)

def feature_sets(x):
    n=len(x);d=x.shape[-1]
    first=x
    # Conditional second-place feature set: remaining lane characteristics
    # plus ordered lane-pair and leader-strength interaction.
    second=x[:,SECOND,:]
    lead=np.broadcast_to(x[:,:,None,10:11],(n,6,5,1))
    second=np.concatenate((second,lead*second[:,:,:,10:11],
                           lead*second[:,:,:,:6]),axis=-1).astype(np.float32)
    # Pair set is unordered, direction is an independent two-way probability.
    pair=np.concatenate((x[:,U,:]+x[:,V,:],np.abs(x[:,U,:]-x[:,V,:])),axis=-1)
    delta=x[:,U,:]-x[:,V,:]
    direction=np.stack((delta,-delta),axis=2)
    # Joint ordered alternative; no market or outcomes enter features.
    joint=np.concatenate((x[:,I,:],x[:,J,:],x[:,I,10:11]*x[:,J,:6],
                          x[:,J,10:11]*x[:,I,:6]),axis=-1)
    return first,second,pair,direction,joint

def predict(x,w):
    z=np.einsum("...kd,d->...k",x,w,optimize=False)
    return np.exp(z-logsumexp(z,axis=-1,keepdims=True))

def fit(x,y):
    n,k,d=x.shape
    if not n or len(y)!=n:raise ValueError("empty training")
    xy=x[np.arange(n),y].mean(axis=0)
    def fun(w):
        z=np.einsum("nkd,d->nk",x,w,optimize=False)
        l=logsumexp(z,axis=1)
        pr=np.exp(z-l[:,None])
        loss=(l-z[np.arange(n),y]).mean()+L2*.5*np.dot(w,w)
        grad=np.einsum("nk,nkd->d",pr,x,optimize=False)/n-xy+L2*w
        return loss,grad
    opt=minimize(fun,np.zeros(d),jac=True,method="L-BFGS-B",
                 options={"maxiter":60,"ftol":1e-9,"gtol":1e-6})
    if not np.isfinite(opt.x).all():raise ValueError("nonfinite model")
    return opt.x,{"converged":bool(opt.success),"iterations":int(opt.nit),"loss":float(opt.fun)}

def models(x,y,train,test):
    first,second,pair,direction,joint=feature_sets(x)
    t=np.flatnonzero(train);e=np.flatnonzero(test)
    f=I[y[t]];j=J[y[t]];si=np.array([np.flatnonzero(SECOND[i]==k)[0] for i,k in zip(f,j)])
    pi=PAIR_INDEX[y[t]];di=DIR_INDEX[y[t]]
    w1,a=fit(first[t],f)
    w2,b=fit(second[t,f],si)
    wp,c=fit(pair[t],pi)
    wd,d=fit(direction[t,pi],di)
    wj,g=fit(joint[t],y[t])
    p1=predict(first[e],w1)
    p2=predict(second[e],w2)
    pp=predict(pair[e],wp)
    pd=predict(direction[e],wd)
    out={"first_conditional_second":(p1[:,:,None]*p2).reshape(-1,30),
         "unordered_pair_direction":pp[:,PAIR_INDEX]*pd[:,PAIR_INDEX,DIR_INDEX],
         "ordered_joint":predict(joint[e],wj)}
    for p in out.values():
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1),1,rtol=1e-10):
            raise ValueError("probability normalization")
    return out,{"first":a,"second":b,"pair":c,"direction":d,"joint":g}

def run(primary,supp,prior):
    x,y,meta,baseline,coverage=read_cohort(primary,supp,prior)
    dates=np.asarray([m[0] for m in meta]);months=np.asarray([d[:7] for d in dates])
    stats=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    fitlog={};eval_months=[]
    for month in sorted(set(months)):
        train=months<month;test=months==month
        # January warm-up: no 2025 history assumed. Evaluate every verified
        # race in each following month using only earlier months.
        if not train.any():continue
        eval_months.append(month)
        pred,log=models(x,y,train,test)
        fitlog[month]={"train_n":int(train.sum()),"eval_n":int(test.sum()),"fit":log}
        pred["fixed_lane_national"]=baseline[test]
        for j,i in enumerate(np.flatnonzero(test)):
            d,v,yen=meta[i];win=PAIRS[y[i]]
            scopes=("all",f"month/{month}",f"venue/{v:02}",
                    "period/first_half" if month<"2026-07" else "period/second_half",f"day/{d}")
            for m,p in pred.items():
                probs=dict(zip(PAIRS,map(float,p[j])))
                for s in scopes:accum(stats[s][m],probs,win,yen)
    report={s:{m:summarize(c) for m,c in q.items()} for s,q in stats.items()}
    # Day-block bootstrap, same dates/resampling for every paired comparison.
    days=sorted(k for k in stats if k.startswith("day/"))
    rng=np.random.default_rng(20261215)
    draw=rng.integers(len(days),size=(2000,len(days)))
    ci={}
    for m in ("first_conditional_second","unordered_pair_direction","ordered_joint"):
        base="fixed_lane_national"
        n=np.array([stats[d][base]["n"] for d in days])
        dn=n[draw].sum(axis=1)
        def diff(key,scale):
            a=np.array([stats[d][m][key]-stats[d][base][key] for d in days])
            z=scale*a[draw].sum(axis=1)/dn
            return [round(float(t),5) for t in np.quantile(z,[.025,.975])]
        ci[m]={"hit_delta_pp_95":diff("expected_hits",100),
               "roi_delta_pp_95":diff("expected_paid",.2),
               "logloss_delta_95":diff("logloss_sum",1)}
    # Do not save per-day model parameters, predictions, or race rows.
    return dict(policy="exacta-chronological-factorization-v11",production_eligible=False,
                coverage=coverage,warmup_n=int((months==min(months)).sum()),eval_months=eval_months,
                metrics={k:v for k,v in report.items() if not k.startswith("day/")},
                paired_day_bootstrap=ci,fit_log=fitlog,
                limitations=["Frozen v6 archive cohort; v8 additional live/partial days not included in this first learned comparison.",
                    "Monthly expanding fit uses only earlier months; January warm-up. No odds, exhibition, same-day form, or results in inputs.",
                    "Predeclared fixed regularization; retrospective out-of-time test, not a truly untouched prospective test.",
                    "All three variants compared on exactly the same race rows. No model selection or production adoption.",
                    "Tie-neutral virtual five-point expectations are not actual historical wagers. Day bootstrap is descriptive, not adjusted for multiple tests."])

def selftest():
    rng=np.random.default_rng(9)
    x=rng.normal(size=(40,6,19)).astype(np.float32)
    y=rng.integers(30,size=40)
    train=np.arange(40)<30
    p,_=models(x,y,train,~train)
    assert set(p)=={"first_conditional_second","unordered_pair_direction","ordered_joint"}
    for z in p.values():assert z.shape==(10,30) and np.allclose(z.sum(axis=1),1)
    print("factorization selftest passed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("primary","supplement","prior","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--primary-sha",required=True);p.add_argument("--supplement-sha",required=True)
    a=p.parse_args();selftest()
    r=run(a.primary,a.supplement,load(a.prior))
    r.update(primary_commit=a.primary_sha,supplement_commit=a.supplement_sha)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"coverage":r["coverage"],"overall":r["metrics"]["all"],"ci":r["paired_day_bootstrap"]},ensure_ascii=False))
