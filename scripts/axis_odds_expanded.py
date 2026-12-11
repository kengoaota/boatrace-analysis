"""Audit historical fixed-ticket return estimates using timestamped preclose quotes."""
import argparse,collections,csv,gzip,itertools,json,math
from datetime import datetime
from pathlib import Path
import numpy as np
from axis_confidence_replay import MODELS,ORDER_INDEX,key
GROUPS=("baseline","full_shrunk")
SCOPES=("12_to_8","24_to_8")
def ts(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError("naive timestamp")
    return t
def snapshot(root,k):
    d,v,r=k;folder=root/"live"/d/"timed"/f"{v:02d}-{r:02d}"
    if not folder.exists():return None,"no_timed_folder"
    options=[];reasons=collections.Counter()
    for f in sorted(folder.glob("*-10.json")):
        try:
            j=json.loads(f.read_text());p=j.get("pages",{}).get("odds3t",{})
            if int(j.get("slot",-1))!=10 or p.get("status")!="saved":raise ValueError("unsaved")
            cut=ts(j["deadline"]);fetch=ts(p["fetched_at"]);pub=ts(p["publisher_at"]);req=ts(p["requested_at"])
            if cut.date().isoformat()!=d or ts(p["deadline"])!=cut:raise ValueError("deadline_mismatch")
            if not (480<=(cut-fetch).total_seconds()<=720 and 480<=(cut-pub).total_seconds()<=720 and req<=fetch<cut and pub<=fetch):raise ValueError("timestamp_outside_window")
            odds={str(a).replace("-",""):float(b) for a,b in p["odds"].items()}
            if set(odds)!=set(ORDER_INDEX) or any(not math.isfinite(x) or x<1 for x in odds.values()):raise ValueError("incomplete_odds")
            options.append((abs((cut-fetch).total_seconds()-600),fetch,f,odds))
        except (ValueError,TypeError,KeyError) as e:reasons[str(e)]+=1
    if not options:return None,"invalid_snapshot" if reasons else "no_10min_slot"
    _,_,f,odds=min(options,key=lambda x:(x[0],x[1],str(x[2])))
    return (odds,str(f.relative_to(root))),None
def metric(xs,total):
    n=len(xs);stake=800*n;paid=sum(x["paid"] for x in xs);hits=sum(x["hit"] for x in xs)
    return {"n":n,"eligible":total,"coverage_pct":100*n/total if total else None,"hits":hits,"hit_pct":100*hits/n if n else None,"stake":stake,"paid":paid,"profit":paid-stake,"roi":100*paid/stake if n else None,"mean_estimated_roi":float(np.mean([x["estimate"] for x in xs]))*100 if n else None}
def summarize(xs):
    bins=[[],[],[],[]]
    for x in xs:bins[int(np.searchsorted([.8,1.,1.2],x["estimate"],side="right"))].append(x)
    return {"all":metric(xs,len(xs)),"estimate_bands":[metric(z,len(xs)) for z in bins]}
def valid(o):
    return set(o)==set(ORDER_INDEX) and all(math.isfinite(v) and v>=1 for v in o.values())

def public_quotes(root,index):
    # Only rows approved by the existing official-cutoff validation index.
    wanted=collections.defaultdict(dict)
    with gzip.open(index,"rt",encoding="utf8") as f:
        for j in map(json.loads,f):
            if j["market"]=="tierce" and j["slot"]==10 and j["quality"]=="exact_timestamp" and j["source"].startswith("od3/") and 8<=j["gap_minutes"]<=12:
                wanted[j["source"]][int(j["record"])]=(j["date"],int(j["venue"]),int(j["race"]))
    out={}
    for name,lines in wanted.items():
        with (root/name).open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            cols={c[len("3連単_"):].replace("-","").replace("=",""):c for c in reader.fieldnames if c.startswith("3連単_")}
            for i,row in enumerate(reader,2):
                if i not in lines:continue
                k=lines[i]
                assert (row["レース日"],int(row["レース場"]),int(row["レース回"].rstrip("R")))==k
                assert row["レースコード"]==k[0].replace("-","")+f"{k[1]:02d}{k[2]:02d}"
                odds={t:float(row[c]) for t,c in cols.items()}
                if valid(odds):out[k]=odds
    return out

def sample_quotes(path):
    rows=collections.defaultdict(dict)
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if int(r["minutes_before"])!=10:continue
            k=(r["race_date"][:10],int(r["venue_code"]),int(r["race_no"]))
            assert r["race_id"]==k[0].replace("-","")+f"-{k[1]:02d}-{k[2]:02d}"
            t=r["combination"].strip().replace("-","")
            if t not in ORDER_INDEX:raise ValueError("sample combination")
            try:o=float(r["odds"])
            except (TypeError,ValueError):continue
            if not math.isfinite(o) or not 1<=o<9999:continue
            if t in rows[k]:raise ValueError("duplicate sample")
            rows[k][t]=o
    return {k:v for k,v in rows.items() if valid(v)}

def biyori_quotes(root):
    out={}
    for f in root.glob("*/*.json"):
        j=json.loads(f.read_text());k=(j["date"],int(j["venue"]),int(j["race"]))
        assert f.parent.name==k[0] and f.stem==f"{k[1]:02d}-{k[2]:02d}"
        if j.get("status")!="parsed" or j.get("market")!="tierce" or j.get("slots",{}).get("10",{}).get("quality")!="source_relative_label":continue
        o={t.replace("-",""):float(v) for t,v in j.get("odds",{}).get("10",{}).items()}
        if valid(o):out[k]=o
    return out

def main(a):
    with gzip.open(a.rows,"rt",encoding="utf8") as f:rows=json.load(f)
    assert len(rows)==13500
    archive=np.load(a.independent,allow_pickle=False)
    ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(archive["keys"])}
    stack=[]
    for m in MODELS:
        p=archive["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        stack.append(p/p.sum(1,keepdims=True))
    sources={"public_timestamp":public_quotes(a.public,a.index),"sample_label":sample_quotes(a.sample),"biyori_label":biyori_quotes(a.biyori)}
    counts=collections.Counter()
    mean=np.mean(stack,axis=0);missing=collections.Counter();daily=collections.defaultdict(collections.Counter);groups=collections.defaultdict(list)
    for r in sorted(rows,key=key):
        k=key(r);daily[k[0]]["eligible"]+=1
        snap,reason=snapshot(a.live,k)
        if snap:odds,path=snap;source="live_timestamp"
        else:
            source=next((name for name,values in sources.items() if k in values),None)
            if not source:missing[reason]+=1;daily[k[0]][reason]+=1;continue
            odds=sources[source][k];path=source
        counts[source]+=1
        daily[k[0]]["matched"]+=1
        p=mean[ix[k]]
        for ax in GROUPS:
            for scope in SCOPES:
                z=r["variants"][ax][scope];tickets=z["tickets"]
                assert len(set(tickets))==8
                estimate=sum(float(p[ORDER_INDEX[t]])*odds[t] for t in tickets)/8
                groups[ax+"_"+scope].append({"day":k[0],"venue":k[1],"race":k[2],"hit":z["hit"],"paid":z["paid"],"estimate":estimate,"snapshot":path,"source":source})
    matched=sum(x["matched"] for x in daily.values())
    assert matched+sum(missing.values())==13500
    report={"research_only":True,"retrospective":True,"live_source_sha":a.live_sha,"source_n":13500,"matched_n":matched,"unmatched":dict(missing),"daily":dict(daily),"bands":["under 80%","80 to under 100%","100 to under 120%","120% and above"],"groups":{},"limitations":["Only actual 10-minute slot snapshots with complete 120 quotes, publication and fetch time 8-12 minutes before cutoff; no closing odds or reacquisition substitution. Unmatched races explicitly excluded from the matched-cohort comparison.","Fixed saved tickets, same historical six-model diagnostic probability mean; estimate is uncalibrated and not a validated expected return. Bands fixed in advance; no tuning, no recommendation, no actual purchase. Actual payout from existing verified settlement, not snapshot quote. Historical archive not prospectively frozen, timing of its exhibition inputs not individually verified.","Sparse or concentrated snapshot coverage can make results unrepresentative; no production change."]}
    report["source_counts"]=dict(counts)
    report["source_inventory"]={k:len(v) for k,v in sources.items()}
    report["limitations"]=["Fixed saved tickets and uncalibrated six-model diagnostic probability mean. Historical descriptive evaluation only; no ticket changes, no real wagers. Source-relative labels are not independently confirmed publication times. Public timestamps validated against planned deadline using pinned source index. Exact live snapshots retain original stricter timing rules. Payouts include all high payouts. No closing odds substituted. Missing data excluded only for matched-cohort comparison; no extrapolation to full population. Sample raw odds not republished."]
    for ax in GROUPS:
        for scope in SCOPES:
            g=ax+"_"+scope;xs=groups[g]
            assert len(xs)==matched
            report["groups"][g]={"overall":summarize(xs),"by_source":{q:summarize([x for x in xs if x["source"]==q]) for q in sorted(counts)},"daily":{d:summarize([x for x in xs if x["day"]==d]) for d in sorted({x["day"] for x in xs})}}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(dict(groups),f,separators=(",",":"))
    print(json.dumps({"matched":matched,"missing":dict(missing),"groups":{k:v["overall"] for k,v in report["groups"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("rows","independent","live","out","public","index","sample","biyori"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--live-sha",required=True)
    main(p.parse_args())
