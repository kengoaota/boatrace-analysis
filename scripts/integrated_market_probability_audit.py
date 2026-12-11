"""Aggregate historical probability comparison with archived market quotes; no selection or returns."""
import argparse,collections,itertools,json
from pathlib import Path
import numpy as np
from axis_odds_expanded import snapshot,public_quotes,ORDER_INDEX

ORD=np.array(list(itertools.permutations(range(6),3)))
assert all(ORDER_INDEX["".join(str(x+1) for x in r)]==i for i,r in enumerate(ORD))
PRESENT=(ORD[:,:,None]==np.arange(6)).any(1).astype(float)
def normalize(p):
    assert np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
    return p/p.sum(1,keepdims=True)
def scores(p,actual):
    n=len(actual)
    if not n:return {"n":0}
    i=np.arange(n);first=p@((ORD[:,0,None]==np.arange(6)).astype(float))
    y=ORD[actual];top=p@PRESENT
    return {"n":n,"order_log_loss":float(-np.log(p[i,actual].clip(1e-15)).mean()),"order_brier":float((p*p).sum(1).mean()-2*p[i,actual].mean()+1),"first_accuracy":float(100*(first.argmax(1)==y[:,0]).mean()),"top3_brier":float(np.mean((top-PRESENT[actual])**2))}
def main(a):
    z=np.load(a.distributions,allow_pickle=False)
    keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    assert len(keys)==len(set(keys))==13500
    yy=np.asarray(z["truth"],int)
    actual=np.argmax((ORD[None,:,:]==yy[:,None,:]).all(2),axis=1)
    assert np.array_equal(ORD[actual],yy)
    names={"J2":"I7_original","J3":"independent_mean","J5":"independent_plus_X_E","J7":"article_independent_X_E_equal"}
    models={name:normalize(z[key].astype(float)) for name,key in names.items()}
    assert abs(scores(models["J5"],actual)["order_log_loss"]-3.800378035895707)<1e-6
    pub=public_quotes(a.public,a.index)
    matched=[];q=[];src=[];missing=collections.Counter();coverage=collections.defaultdict(collections.Counter)
    for i,k in enumerate(keys):
        coverage[k[0][:7]]["eligible"]+=1
        snap,reason=snapshot(a.live,k)
        if snap:odds,_=snap;source="live_timestamp"
        elif k in pub:odds=pub[k];source="public_timestamp"
        else:missing[reason]+=1;continue
        o=np.array([odds["".join(str(x+1) for x in row)] for row in ORD])
        assert np.isfinite(o).all() and (o>=1).all()
        raw=1/o;q.append(raw/raw.sum());matched.append(i);src.append(source);coverage[k[0][:7]][source]+=1
    ix=np.array(matched,int)
    assert len(ix)>0 and len(ix)+sum(missing.values())==13500
    M=np.array(q);src=np.array(src);y=actual[ix];days=np.array([keys[i][0] for i in ix])
    P={"market_proxy":M,**{k:p[ix] for k,p in models.items()}}
    # Use broad groups of equally ranked market outcomes, not individual selections.
    # Stable index tie-break recorded; group-level comparison only.
    rank=np.argsort(np.argsort(-M,axis=1,kind="stable"),axis=1,kind="stable")+1
    ties=int(np.any(np.diff(np.sort(M,axis=1),axis=1)==0,axis=1).sum())
    entropy=-np.sum(M*np.log(M.clip(1e-15)),axis=1)/np.log(120)
    cuts=np.quantile(entropy,[.25,.5,.75]);ent_group=np.searchsorted(cuts,entropy,side="right")
    report={"research_only":True,"total":len(keys),"matched":len(ix),"unmatched":dict(missing),"coverage":dict(coverage),"source_counts":dict(collections.Counter(src.tolist())),"market_entropy_quartiles":cuts.tolist(),"races_with_tied_quotes":ties,"metrics":{},"limitations":["Only pinned live and public timestamp-validated 8-12 minute historical quotes in complete 120-outcome tables; source-relative labels and closing odds excluded. Public timestamps are indexed against planned deadlines; live timestamps require publisher and fetch time. Inverse odds normalized to unit mass are an illustrative market probability proxy, not true probabilities. Historical model inputs are not all individually timestamp-authenticated; matched sample may be biased. No betting policy, selection optimization, returns, or production changes."]}
    loss={}
    for name,p in P.items():
        x={"overall":scores(p,y),"by_source":{},"monthly":{},"market_rank_groups":{},"market_entropy_groups":{}}
        for source in sorted(set(src.tolist())):
            b=src==source;x["by_source"][source]=scores(p[b],y[b])
        for month in sorted(set(d[:7] for d in days)):
            b=np.char.startswith(days,month);x["monthly"][month]=scores(p[b],y[b])
        for lo,hi in ((1,10),(11,30),(31,60),(61,120)):
            group=(rank>=lo)&(rank<=hi);observed=group[np.arange(len(y)),y]
            mass=(p*group).sum(1)
            x["market_rank_groups"][f"{lo}-{hi}"]={"n":len(y),"predicted_mass_pct":float(100*mass.mean()),"observed_pct":float(100*observed.mean()),"brier":float(np.mean((mass-observed)**2))}
        for j in range(4):
            b=ent_group==j;x["market_entropy_groups"][str(j+1)]=scores(p[b],y[b])
        report["metrics"][name]=x
        loss[name]=-np.log(p[np.arange(len(y)),y].clip(1e-15))
    unique=sorted(set(days.tolist()));rng=np.random.default_rng(20261212);draw=rng.integers(0,len(unique),(4000,len(unique)))
    report["paired_order_loss_delta_ci95"]={}
    for name in models:
        delta=loss[name]-loss["market_proxy"]
        dat=np.array([[int((days==d).sum()),float(delta[days==d].sum())] for d in unique])
        b=dat[draw].sum(1);report["paired_order_loss_delta_ci95"][name]=np.quantile(b[:,1]/b[:,0],[.025,.975]).tolist()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"total":len(keys),"matched":len(ix),"source_counts":report["source_counts"],"metrics":{k:v["overall"] for k,v in report["metrics"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("distributions","public","index","live","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
