"""Post-event final quote coverage and aggregate probability scores, not a purchase policy."""
import argparse,collections,gzip,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from integrated_market_probability_audit import ORD,normalize,scores
TRIO=np.array(list(itertools.combinations(range(6),3)))
MAP=(np.sort(ORD,axis=1)[:,None,:]==TRIO[None,:,:]).all(2).astype(float)
assert np.all(MAP.sum(1)==1) and np.all(MAP.sum(0)==6)
LABELS={"tierce":["-".join(str(x+1) for x in row) for row in ORD],"trio":["-".join(str(x+1) for x in row) for row in TRIO]}
def inspect(series,market):
    obs=[x for x in series.get("observations",[]) if x.get("final") is True and x.get("time")=="最終"]
    if not obs:return None,"no_final"
    if any(x.get("count")!=len(x.get("odds",{})) for x in obs):return None,"count_mismatch"
    rows=[x["odds"] for x in obs]
    if any(x!=rows[0] for x in rows[1:]):return None,"conflicting_final"
    o=rows[0]
    if set(o)!=set(LABELS[market]):return None,"incomplete_final"
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<1 for x in o.values()):return None,"invalid_value"
    inv=1/np.array([o[t] for t in LABELS[market]],float)
    return inv/inv.sum(),"complete_final"
def categorical(p,truth):
    if not len(truth):return {"n":0}
    a=p[np.arange(len(p)),truth]
    return {"n":len(p),"log_loss":float(-np.log(a.clip(1e-15)).mean()),"brier":float(np.mean((p*p).sum(1)-2*a+1))}
def main(a):
    z=np.load(a.distributions,allow_pickle=False)
    keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    assert len(keys)==len(set(keys))==13500
    idx={k:i for i,k in enumerate(keys)}
    yy=np.asarray(z["truth"],int);actual=np.argmax((ORD[None,:,:]==yy[:,None,:]).all(2),axis=1)
    assert np.array_equal(ORD[actual],yy)
    names={"J2":"I7_original","J3":"independent_mean","J5":"independent_plus_X_E","J7":"article_independent_X_E_equal"}
    models={k:normalize(z[v].astype(float)) for k,v in names.items()}
    assert abs(scores(models["J5"],actual)["order_log_loss"]-3.800378035895707)<1e-6
    full=collections.defaultdict(collections.Counter);matched=collections.defaultdict(dict);cohort=collections.defaultdict(collections.Counter);seen=set();days=0;daily=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    for f in sorted(a.archive.glob("*.json.gz")):
        d=f.name[:-8]
        mf=f.with_name(d+".manifest.json");meta=json.loads(mf.read_text())
        raw=f.read_bytes()
        assert meta["date"]==d and hashlib.sha256(raw).hexdigest()==meta["sha256"]
        rows=json.loads(gzip.decompress(raw))["races"];days+=1
        for r in rows:
            k=(r["date"],int(r["venue"]),int(r["race"]))
            assert k[0]==d and k not in seen and 1<=k[1]<=24 and 1<=k[2]<=12
            seen.add(k)
            for market in LABELS:
                p,status=inspect(r.get("series",{}).get(market,{}),market)
                full[market][status]+=1
                if k not in idx:continue
                cohort[market][status]+=1;daily[d[:7]][market][status]+=1
                if p is not None:matched[market][idx[k]]=p
    report={"research_only":True,"archive_days":days,"archive_races":len(seen),"archive_coverage":dict(full),"evaluation_total":len(keys),"evaluation_missing_archive":len(set(keys)-seen),"evaluation_coverage":dict(cohort),"monthly_coverage":dict(daily),"markets":{},"limitations":["Only source-labeled final observations, validated by saved manifest hashes; source final label is not an independently authenticated official timestamp. Partial tables are never normalized or used as full probabilities. No odds fed back into historical predictions. No purchase, return, or production changes. Complete three-boat unordered probabilities are not a substitute for full ordered probabilities. Retrospective dates reused."]}
    for market in LABELS:
        ix=np.array(sorted(matched[market]),int)
        assert len(ix)==cohort[market]["complete_final"]
        if not len(ix):
            report["markets"][market]={"n":0,"reason":"no complete final tables"};continue
        M=np.array([matched[market][i] for i in ix])
        ps={"final_market_proxy":M,**{name:(p[ix] if market=="tierce" else p[ix]@MAP) for name,p in models.items()}}
        y=actual[ix] if market=="tierce" else MAP[actual[ix]].argmax(1)
        date=np.array([keys[i][0] for i in ix]);v=np.array([keys[i][1] for i in ix])
        out={"n":len(ix),"scores":{},"paired_day_delta_ci95":{}}
        loss={}
        for name,p in ps.items():
            out["scores"][name]={"all":categorical(p,y),"monthly":{},"venue":{}}
            if market=="tierce":out["scores"][name]["rank_scores"]=scores(p,y)
            for mo in sorted(set(x[:7] for x in date)):
                b=np.char.startswith(date,mo);out["scores"][name]["monthly"][mo]=categorical(p[b],y[b])
            for vv in sorted(set(v.tolist())):
                b=v==vv;out["scores"][name]["venue"][str(vv)]=categorical(p[b],y[b])
            loss[name]=-np.log(p[np.arange(len(y)),y].clip(1e-15))
        ds=sorted(set(date.tolist()));rng=np.random.default_rng(20261212);draw=rng.integers(0,len(ds),(4000,len(ds)))
        for name in models:
            delta=loss[name]-loss["final_market_proxy"]
            dat=np.array([[int((date==d).sum()),float(delta[date==d].sum())] for d in ds])
            b=dat[draw].sum(1);out["paired_day_delta_ci95"][name]=np.quantile(b[:,1]/b[:,0],[.025,.975]).tolist()
        report["markets"][market]=out
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"archive_days":days,"archive_races":len(seen),"archive_coverage":dict(full),"evaluation_coverage":dict(cohort),"markets":{k:{"n":v["n"],"scores":{n:s["all"] for n,s in v.get("scores",{}).items()}} for k,v in report["markets"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("distributions","archive","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
