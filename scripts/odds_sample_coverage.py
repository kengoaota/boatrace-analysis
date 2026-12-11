"""Audit public sample coverage, preserving source labels; never republish raw rows."""
import argparse,collections,csv,gzip,itertools,json,math
from pathlib import Path
ORD={"-".join(map(str,p)) for p in itertools.permutations(range(1,7),3)}
def main(a):
    with gzip.open(a.index,"rt",encoding="utf8") as f:
        existing={(x["date"],int(x["venue"]),int(x["race"]),int(x["slot"])) for x in map(json.loads,f) if x["market"]=="tierce" and x["quality"]=="exact_timestamp"}
    buckets=collections.defaultdict(dict);bad=collections.Counter();seen=set();races=set()
    with a.sample.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            d=r["race_date"][:10];v=int(r["venue_code"]);n=int(r["race_no"]);slot=int(r["minutes_before"])
            assert "2026-09-21"<=d<="2026-09-27" and 1<=v<=24 and 1<=n<=12 and slot in (0,5,10,20,30)
            assert r["race_id"]==d.replace("-","")+f"-{v:02d}-{n:02d}"
            k=(d,v,n,slot);races.add(k[:3])
            t=r["combination"].strip()
            if t not in ORD:
                t="-".join(t)
            assert t in ORD
            assert (k,t) not in seen
            seen.add((k,t))
            try:o=float(r["odds"])
            except (ValueError,TypeError):bad["missing"]+=1;continue
            if not math.isfinite(o) or o<1 or o>=9999:bad["sentinel_or_invalid"]+=1;continue
            buckets[k][t]=o
    report={"source":"AI-boatrace/boatrace-dataset-sample","source_commit":"5cefd36724e10648725ef7fc9dcd0c727f7079ee","existing_index_commit":"93b2459f5f6eeb1224aba00360d8e5cabab8a0e1","range":["2026-09-21","2026-09-27"],"races":len(races),"rows":len(seen),"rejected_values":dict(bad),"slots":{},"limitations":["Source minutes_before labels, not independent timestamp verification. Slot 0 is reported at cutoff, not final official odds. Raw data not copied into repository; only aggregate counts published. Source has permitted derivative and aggregate publication, not raw redistribution.","Additional means absent in existing exact timestamp index at same race/slot, not proof of unique raw data versus all other sources. No missing values imputed."]}
    for s in (30,20,10,5,0):
        ks={k for k in buckets if k[3]==s};full={k for k in ks if set(buckets[k])==ORD}
        report["slots"][s]={"any_valid":len(ks),"complete120":len(full),"partial":len(ks-full),"complete_not_in_old_exact_index":len(full-existing),"complete_overlap":len(full&existing)}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("sample","index","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
