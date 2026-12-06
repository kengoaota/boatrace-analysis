"""Merge public untimed odds separately from verified timestamped observations.
Research archive only. Never assign a pre-cutoff time or fill missing values.
"""
import argparse, collections, datetime as dt, gzip, hashlib, itertools, json, math
from pathlib import Path

SOURCES={
    "turnmark": {"repo":"turnmark/api","commit":"61171196fa85dc9df27cc6149e016897b293bf5a"},
    "boatraceodds":{"repo":"lamrongol/BoatraceOdds","commit":"f6f39008e53dd04f0e01106d8ffe5271ecd99254"},
}
BASELINE="93b2459f5f6eeb1224aba00360d8e5cabab8a0e1"
EXCLUDE={f"2026-04-{d}" for d in range(24,29)}
KEYS={"trio":{"-".join(map(str,x)) for x in itertools.combinations(range(1,7),3)},
      "tierce":{"-".join(map(str,x)) for x in itertools.permutations(range(1,7),3)}}

def lines(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            if line.strip():yield json.loads(line)

def flatten(obj,market):
    out={}
    def walk(node,prefix):
        if len(prefix)==3:
            key="-".join(prefix)
            if key in KEYS[market] and type(node) in (int,float) and math.isfinite(node) and node>0:
                out[key]=node
            return
        if isinstance(node,dict):
            for k,v in node.items():
                if str(k) in "123456" and len(str(k))==1:
                    walk(v,prefix+[str(k)])
    walk(obj,[])
    return out

def is_complete(values,market):
    return set(values)==KEYS[market]

def identities(obj,day,v,r,number_key):
    return obj.get("date")==day and str(obj.get("stadium_number"))==str(v) and str(obj.get(number_key))==str(r)

def load_source(root,source,day,counts):
    path=root/(day.replace("-","")+".json")
    if not path.is_file():
        counts[source+"_missing_day_file"]+=1
        return {}
    data=json.loads(path.read_text(encoding="utf-8"))
    out={}
    if source=="turnmark":
        iterator=((v,r,entry,entry.get("odds")) for v,stadium in data["programs"]["stadiums"].items()
                  for r,entry in stadium["races"].items())
    else:
        iterator=((x["stadium_number"],x["number"],x,x) for x in data["odds"])
    for v,r,entry,odds in iterator:
        v,r=int(v),int(r)
        number_key="race_number" if source=="turnmark" else "number"
        if not (1<=v<=24 and 1<=r<=12 and identities(entry,day,v,r,number_key)):
            counts[source+"_identity_rejected"]+=1
            continue
        if not isinstance(odds,dict) or not identities(odds,day,v,r,number_key):
            counts[source+"_missing_or_invalid_odds"]+=1
            continue
        key=(v,r)
        if key in out:
            raise ValueError(f"duplicate source race {source} {day} {key}")
        maps={"trio":flatten(odds.get("trio" if source=="turnmark" else "trio_odds"),"trio"),
              "tierce":flatten(odds.get("trifecta" if source=="turnmark" else "trifecta_odds"),"tierce")}
        if any(maps.values()):out[key]=maps
    return out

def write_gz(path,obj):
    raw=json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    payload=gzip.compress(raw,mtime=0)
    path.write_bytes(payload)
    if json.loads(gzip.decompress(path.read_bytes()))!=obj:raise ValueError("readback failed")
    return hashlib.sha256(payload).hexdigest()

def main(a):
    expected=collections.defaultdict(set)
    known=collections.defaultdict(set)
    for x in lines(a.gaps):
        expected[x["date"]].add((x["venue"],x["race"]))
    for x in lines(a.index):
        d,v,r=x["date"],x["venue"],x["race"]
        expected[d].add((v,r))
        known[d,v,r].add((x["slot"],x["market"],x["quality"]))
    audit=json.loads(a.coverage.read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    report={"baseline_commit":BASELINE,"sources":SOURCES,"excluded_dates":sorted(EXCLUDE),
            "period":[audit["start"],audit["end"]],"days":{},"totals":{},
            "policy":"Observed_at unknown. No pre-cutoff eligibility. Preserve baseline index unchanged. Do not join market values across source snapshots or overwrite conflicts."}
    totals=collections.Counter()
    for day,row in sorted(audit["daily"].items()):
        if day in EXCLUDE:continue
        keys=expected[day]
        if len(keys)!=row["official_program_races"]:
            raise ValueError(f"official identity count mismatch {day}: {len(keys)} != {row['official_program_races']}")
        c=collections.Counter(target_races=len(keys))
        maps={s:load_source(getattr(a,s),s,day,c) for s in SOURCES}
        for s,src in maps.items():
            c[s+"_unmatched_races"]=len(set(src)-keys)
        records=[]
        for v,r in sorted(keys):
            existing=known[day,v,r]
            snapshots={}
            for s,src in maps.items():
                z=src.get((v,r))
                if z:
                    snapshots[s]={"observed_at":None,"precutoff_eligible":False,
                                  "odds":z}
            rec={"venue":v,"race":r,"snapshots":snapshots,"complete_sources":{}}
            for market in KEYS:
                available=[s for s,z in snapshots.items() if is_complete(z["odds"][market],market)]
                rec["complete_sources"][market]=available
                for s in available:c[s+"_complete_"+market]+=1
                if available:
                    c["untimed_complete_"+market]+=1
                    if not any(m==market for _,m,_ in existing):
                        c["new_complete_untimed_only_"+market]+=1
                    else:c["existing_timed_and_untimed_"+market]+=1
                    if len(available)==2:
                        a1,a2=(snapshots[s]["odds"][market] for s in available)
                        if a1!=a2:c["untimed_source_conflict_"+market]+=1
                else:c["still_missing_untimed_"+market]+=1
                for slot in (20,15,10):
                    if (slot,market,"exact_timestamp") not in existing:
                        c[f"missing_exact_{slot}_{market}"]+=1
            if any(all(s in rec["complete_sources"][m] for m in KEYS) for s in SOURCES):
                c["untimed_both_complete_same_source"]+=1
            if snapshots:records.append(rec)
        c["races_with_any_untimed_snapshot"]=len(records)
        payload={"date":day,"status":"untimed_reference_only","races":records}
        checksum=write_gz(a.output/(day+".json.gz"),payload)
        report["days"][day]={**c,"sha256":checksum}
        totals.update(c)
    report["totals"]=dict(totals)
    (a.output/"integration_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report["totals"],ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("turnmark","boatraceodds","index","gaps","coverage","output"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
