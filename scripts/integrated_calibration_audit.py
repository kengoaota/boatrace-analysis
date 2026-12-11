"""Retrospective probability calibration and market-timing audit; aggregate statistics only."""
import argparse,collections,csv,gzip,hashlib,itertools,json
from datetime import datetime
from pathlib import Path
import numpy as np
from integrated_final_quote_audit import inspect,MAP,TRIO,LABELS,categorical
from integrated_market_probability_audit import ORD,normalize,scores
from axis_odds_expanded import ts
def power(p,alpha):
    return normalize(np.exp(alpha*np.log(p.clip(1e-15))))
def pair_audit(p,y):
    inc=(TRIO[:,:,None]==np.arange(6)).any(1).astype(float)
    pairs=list(itertools.combinations(range(6),2))
    inc2=np.stack([inc[:,i]*inc[:,j] for i,j in pairs],axis=1)
    marg=p@inc; joint=p@inc2
    product=np.stack([marg[:,i]*marg[:,j] for i,j in pairs],axis=1)
    truth=inc2[y]
    return {"n":len(y),"joint_brier":float(np.mean((joint-truth)**2)),"marginal_product_brier":float(np.mean((product-truth)**2)),"mean_joint_minus_product":float(np.mean(joint-product))}
def preclose(a,keys):
    wanted=set(keys);rows=collections.defaultdict(dict)
    with gzip.open(a.index,"rt",encoding="utf8") as f:
        for x in map(json.loads,f):
            k=(x["date"],int(x["venue"]),int(x["race"]))
            if k in wanted and x["market"]=="trio" and x["slot"]==10 and x["quality"]=="exact_timestamp" and 8<=x["gap_minutes"]<=12 and x["source"].startswith("od1/"):
                rows[x["source"]][int(x["record"])]=k
    out={}
    for name,lines in rows.items():
        with (a.public/name).open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            cols={c[len("3連複_"):].replace("=","-"):c for c in reader.fieldnames if c.startswith("3連複_")}
            assert set(cols)==set(LABELS["trio"])
            for i,row in enumerate(reader,2):
                if i not in lines:continue
                k=lines[i];assert (row["レース日"],int(row["レース場"]),int(row["レース回"].rstrip("R")))==k
                assert row["レースコード"]==k[0].replace("-","")+f"{k[1]:02d}{k[2]:02d}"
                o=np.array([float(row[cols[t]]) for t in LABELS["trio"]])
                if np.isfinite(o).all() and (o>=1).all():
                    gap=(datetime.fromisoformat(k[0]+"T"+row["締切時刻"]+":00+09:00")-datetime.fromisoformat(row["取得日時"])).total_seconds()
                    if 480<=gap<=720 and (k not in out or abs(gap-600)<out[k][0]):out[k]=(abs(gap-600),normalize((1/o)[None,:])[0],"public_timestamp")
    for k in keys:
        d,v,r=k;folder=a.live/"live"/d/"timed"/f"{v:02d}-{r:02d}";opts=[]
        for f in sorted(folder.glob("*-10.json")):
            try:
                j=json.loads(f.read_text());p=j["pages"]["odds3f"]
                if int(j["slot"])!=10 or p["status"]!="saved":continue
                cut=ts(j["deadline"]);fetch=ts(p["fetched_at"]);pub=ts(p["publisher_at"]);req=ts(p["requested_at"])
                if cut.date().isoformat()!=d or ts(p["deadline"])!=cut or not (480<=(cut-fetch).total_seconds()<=720 and 480<=(cut-pub).total_seconds()<=720 and req<=fetch<cut and pub<=fetch):continue
                o=p["odds"]
                if set(o)!=set(LABELS["trio"]):continue
                x=np.array([float(o[t]) for t in LABELS["trio"]])
                if np.isfinite(x).all() and (x>=1).all():opts.append((abs((cut-fetch).total_seconds()-600),str(f),normalize((1/x)[None,:])[0]))
            except (ValueError,TypeError,KeyError):continue
        if opts:
            gap,_,p=min(opts,key=lambda x:(x[0],x[1]));out[k]=(gap,p,"live_timestamp")
    return out
def main(a):
    z=np.load(a.distributions,allow_pickle=False);keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    idx={k:i for i,k in enumerate(keys)}
    assert len(idx)==len(keys)==13500
    yy=np.asarray(z["truth"],int);actual=np.argmax((ORD[None,:,:]==yy[:,None,:]).all(2),axis=1);assert np.array_equal(ORD[actual],yy)
    y=MAP[actual].argmax(1);date=np.array([k[0] for k in keys]);month=np.array([d[:7] for d in date])
    ps={"J5":normalize(z["independent_plus_X_E"].astype(float)),"J7":normalize(z["article_independent_X_E_equal"].astype(float))}
    assert abs(scores(ps["J5"],actual)["order_log_loss"]-3.800378035895707)<1e-6
    final={}
    for d in sorted(set(date.tolist())):
        f=a.archive/(d+".json.gz");meta=json.loads(f.with_name(d+".manifest.json").read_text());raw=f.read_bytes()
        assert meta["date"]==d and hashlib.sha256(raw).hexdigest()==meta["sha256"]
        for r in json.loads(gzip.decompress(raw))["races"]:
            k=(r["date"],int(r["venue"]),int(r["race"]))
            if k in idx:
                p,status=inspect(r.get("series",{}).get("trio",{}),"trio")
                if p is not None:
                    assert k not in final;final[k]=p
    assert len(final)==13480
    report={"research_only":True,"n":len(keys),"final_trio_n":len(final),"chronological_calibration":{},"pair_dependence":{},"market_timing":{},"limitations":["Retrospective diagnostic, already explored historical interval. Temperature chosen using only prior calendar months, fixed grid. Final market proxy used for post-event assessment only, never as model input. No tickets, payout, purchase rules or production changes. Pair dependence is statistical co-occurrence, not a causal interaction. Source final label not independently authenticated. Strict timestamp overlap may be small."]}
    ix=np.array(sorted(idx[k] for k in final));F=np.array([final[keys[i]] for i in ix])
    grid=np.linspace(.6,1.6,41)
    for name,p,truth,months in [(k,v@MAP,y,month) for k,v in ps.items()]+[("final_market_proxy",F,y[ix],month[ix])]:
        out={"by_month":{}}
        for m in sorted(set(months.tolist()))[1:]:
            tr=months<m;te=months==m
            alpha=float(min(grid,key=lambda t:categorical(power(p[tr],t),truth[tr])["log_loss"]))
            out["by_month"][m]={"train_n":int(tr.sum()),"alpha":alpha,"uncalibrated":categorical(p[te],truth[te]),"calibrated":categorical(power(p[te],alpha),truth[te])}
        report["chronological_calibration"][name]=out
    for name,p in ps.items():report["pair_dependence"][name]={"all":pair_audit(p@MAP,y),"monthly":{m:pair_audit((p@MAP)[month==m],y[month==m]) for m in sorted(set(month.tolist()))}}
    before=preclose(a,keys)
    common=sorted(set(before)&set(final))
    timing={"n":len(common),"sources":dict(collections.Counter(before[k][2] for k in common))}
    if common:
        b=np.array([before[k][1] for k in common]);f=np.array([final[k] for k in common]);yy=y[[idx[k] for k in common]]
        timing.update({"preclose":categorical(b,yy),"final":categorical(f,yy),"mean_total_variation":float(np.abs(b-f).sum(1).mean()/2),"monthly":{}})
        for m in sorted(set(k[0][:7] for k in common)):
            mask=np.array([k[0][:7]==m for k in common]);timing["monthly"][m]={"preclose":categorical(b[mask],yy[mask]),"final":categorical(f[mask],yy[mask]),"mean_total_variation":float(np.abs(b[mask]-f[mask]).sum(1).mean()/2)}
    report["market_timing"]=timing
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("distributions","archive","public","index","live","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
