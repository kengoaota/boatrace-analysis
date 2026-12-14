"""Summarize saved relative-label odds, without reclassifying them as exact timestamp observations."""
import json,gzip,collections,itertools,math
from pathlib import Path
root=Path("biyori-odds")
expected={"-".join(map(str,t)) for t in itertools.permutations(range(1,7),3)}
gaps={}
for line in gzip.decompress(Path("gap-input/annual_missing_slots.jsonl.gz").read_bytes()).decode().splitlines():
    x=json.loads(line);k=(x["date"],int(x["venue"]),int(x["race"]))
    gaps[k]={(int(y["slot"]),y["market"]) for y in x["missing_exact"]}
files=collections.Counter();complete=collections.Counter();matched=collections.Counter();bad=collections.Counter();dates=collections.defaultdict(collections.Counter)
ordered=collections.Counter()
probe=collections.Counter()
pairs={f"{a}-{b}" for a,b in itertools.permutations(range(1,7),2)}
seen=set()
for p in sorted(root.glob("*/*.json")):
    try:
        x=json.loads(p.read_text());k=(x["date"],int(x["venue"]),int(x["race"]))
        assert p.parent.name==k[0] and p.stem==f"{k[1]:02d}-{k[2]:02d}" and k not in seen
        seen.add(k);files[x["status"]]+=1;dates[k[0]]["files"]+=1
        if x["status"]!="parsed":continue
        e=x.get("exacta_history",{})
        if e:
            probe[e.get("status","unknown")]+=1
            if e.get("market")=="exacta" and e.get("quality")=="source_relative_label_only":
                for slot,quotes in e.get("odds",{}).items():
                    if set(quotes)==pairs and all(type(q) in (int,float) and math.isfinite(q) and q>=1 for q in quotes.values()):
                        ordered[slot]+=1
        for slot,v in x.get("slots",{}).items():
            odds=x.get("odds",{}).get(slot,{})
            ok=set(odds)==expected and all(isinstance(y,(float,int)) and math.isfinite(y) and y>=1 for y in odds.values())
            if ok and v.get("complete") is True and v.get("quality")=="source_relative_label":
                complete[slot]+=1;dates[k[0]]["complete_"+slot]+=1
                if (int(slot),"tierce") in gaps.get(k,set()):matched[slot]+=1
            elif v.get("complete"):bad["invalid_complete_label"]+=1
    except (OSError,ValueError,TypeError,KeyError,AssertionError):bad["unreadable_or_invalid_record"]+=1
eligible={k for k,g in gaps.items() if (10,"tierce") in g or (20,"tierce") in g}
report={"exacta_probe":dict(probe),"exacta_complete_30":dict(ordered),"quality":"source_relative_label_only","files":dict(files),"complete_120":dict(complete),"matched_missing_exact_slots_relative_label_only":dict(matched),"unattempted_candidate_races":len(eligible-seen),"invalid":dict(bad),"daily":{d:dict(v) for d,v in sorted(dates.items())},"limitations":["No 15-minute or trio history assumed. Exact timestamp coverage is unchanged by relative labels. Existing public source overlap must be checked before adding counts. Older unavailable history cannot be reconstructed from final odds."]}
p=Path("biyori-coverage-summary.json");p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="daily"},ensure_ascii=False))
