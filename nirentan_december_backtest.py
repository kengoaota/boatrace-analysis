"""December historical market benchmark; no claim of executable pre-cutoff returns."""
import collections as C
import datetime as dt
import gzip
import json
import math
from pathlib import Path
from nirentan_annual import collect, git, metric, record, finish

START=dt.date(2026,12,1)
END=dt.date(2026,12,13)
OUT=Path("nirentan_december_backtest.json")
KS=(1,2,3,4,5,6,8,10,12,15,20,25,30)
PAIRS={(a,b) for a in range(1,7) for b in range(1,7) if a!=b}

def load(p):
    if p.suffix==".gz":
        with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
    return json.loads(p.read_text())

def matrix(row):
    try:
        q={tuple(map(int,k.split("-"))):v for k,v in row.get("odds",{}).items()}
        if set(q)!=PAIRS or not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in q.values()):return None
        return q
    except (ValueError,TypeError):return None

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live")]
    _,official=collect(refs[:2],refs[2],START,END)
    prior=load(Path("audit/official_closing_reference.json"))
    metrics=C.defaultdict(lambda:C.defaultdict(metric))
    coverage=C.Counter();daily={}
    for day,off in sorted(official.items()):
        p=Path("baseline")/(day+".json.gz")
        raw=load(p).get("races",{}) if p.exists() else {}
        official_close=prior.get("races",{}) if prior.get("date")==day else {}
        patch=Path("patch")/(day+".json")
        patched=load(patch).get("races",{}) if patch.exists() else {}
        counts=C.Counter(official_normal=len(off))
        for (v,r),(win,yen) in sorted(off.items()):
            key=f"{v:02}-{r:02}"
            sources=[(raw.get(key,{}),"historical_unknown"),(official_close.get(key,{}),"official_closing")]
            x=patched.get(key,{})
            if x.get("source_kind") in ("official_closing","third_party_historical"):
                sources.append((x,"official_closing" if x["source_kind"]=="official_closing" else "historical_unknown"))
            selected=None
            for row,source in sorted(sources,key=lambda x:x[1]!="official_closing"):
                if source=="official_closing" and not row.get("closing"):continue
                q=matrix(row)
                if q is not None:
                    selected=(q,source);break
            if not selected:
                counts["excluded_missing_complete_matrix"]+=1;continue
            q,source=selected
            counts["complete_matrix"]+=1;counts[source]+=1
            # Do not select based on realized outcome; report mismatch, retain score.
            if abs(q[win]*100-yen)>1:counts["winning_quote_mismatch"]+=1
            order=sorted(q,key=lambda t:(q[t],t))
            for n in KS:
                for bucket in ("all",source,day,f"venue_{v:02}"):
                    record(metrics[f"market_top{n}"][bucket],order[:n],win,yen)
                    record(metrics[f"fixed_1_first_top{n}"][bucket],[t for t in order if t[0]==1][:min(n,5)],win,yen)
            for bucket in ("all",source,day,f"venue_{v:02}"):
                record(metrics["fixed_1_2"][bucket],[(1,2)],win,yen)
                record(metrics["fixed_1_2_1_3"][bucket],[(1,2),(1,3)],win,yen)
            counts["scored"]+=1
        coverage.update(counts);daily[day]=dict(counts)
    result=dict(research_only=True,production_eligible=False,source_refs=refs,coverage=dict(coverage),daily=daily,
        patch_used=Path("patch").is_dir(),methods={m:{b:finish(s) for b,s in v.items()} for m,v in metrics.items()},
        limits=["Historical unknown or closing odds are not verified 10-minute observations.",
        "Results are retrospective descriptive benchmarks only, not executable forecasts.",
        "All complete-matrix normal races included, including odds/payout discrepancies.",
        "Excluded races explicitly counted; no inferred odds."])
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("DEC_BT_COVERAGE",json.dumps(result["coverage"]),flush=True)
    for m,v in result["methods"].items():
        x=v.get("all",{})
        if m.startswith("market_") or m in ("fixed_1_2","fixed_1_2_1_3"):
            print("DEC_BT",m,json.dumps(x),flush=True)
if __name__=="__main__":main()
