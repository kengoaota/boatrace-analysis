"""Investigate unresolved archive coverage. Read only; never repair inputs."""
import argparse, collections, json, re
from datetime import date
from pathlib import Path
from annual_program_reference_audit import checked_file
from model.archives import program,results,K_RACE,K_VENUE,validate
from odds_trajectory_research import load

def inspect(root,day):
    folder=root/str(day)
    m=load(folder/"manifest.json")
    try:
        b=program(checked_file(folder,"B",day,m))
        raw=checked_file(folder,"K",day,m)
        k=results(raw)
    except (ValueError,KeyError,TypeError,OSError) as e:
        return {"error":str(e)}
    declared=set(m["files"]["K"]["venues"])
    blocks=collections.defaultdict(list)
    venue=None
    for line in raw.splitlines():
        if match:=K_VENUE.match(line):
            venue=int(match[1])
        elif re.match(r"^\d{2}KEND",line):
            venue=None
        elif venue and re.match(r"^\s{0,6}\d{1,2}R\b",line):
            blocks[venue].append({"header":line.strip()[:100],"matched":bool(K_RACE.match(line))})
    parsed={v for v,r in k}
    counts=collections.Counter()
    for key,boats in b.items():
        if key not in k:counts["no_parsed_result"]+=1;continue
        lanes,pay,_=k[key]
        counts[validate(boats,lanes,pay)]+=1
    return {"declared_venues":sorted(declared),"parsed_venues":sorted(parsed),
            "declared_without_parsed_race":sorted(declared-parsed),
            "parsed_not_declared":sorted(parsed-declared),
            "header_examples":{str(v):blocks.get(v,[])[:12] for v in declared-parsed},
            "program_races":len(b),"parsed_races":len(k),"race_validation":dict(counts),
            "note":"Race validation is diagnostic only; excluded day not reinstated."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--live",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-sha",required=True)
    p.add_argument("--live-sha",required=True)
    a=p.parse_args()
    prev=load(a.prior)
    days={d:inspect(a.root,date.fromisoformat(d)) for d in prev["invalid_archive_dates"]}
    missing={}
    for d in prev["missing_archive_dates"]:
        root=a.live/d
        sch=load(root/"schedule.json")
        keys=set(sch.get("races",{}))
        entries=set().union(*(set(p.stem for p in (root/f).glob("*.json")) for f in ("morning_entries","recovery_entries","archive_entries")))
        results_found={p.stem for p in (root/"results").glob("*.json") if load(p).get("status")=="confirmed"}
        missing[d]={"scheduled":len(keys),"entry_file_present":len(keys&entries),"confirmed_file_present":len(keys&results_found),"entry_and_confirmed_file_present":len(keys&entries&results_found),
                    "note":"Presence only; not proof of valid entry, timestamp or settlement."}
    report={"policy":"annual-gap-diagnostic-v7","source_commit":a.source_sha,"live_commit":a.live_sha,"invalid_day_diagnostics":days,"missing_day_live_inventory":missing,"production_eligible":False}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,ensure_ascii=False))
