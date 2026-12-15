"""Recover only independently verifiable race cohorts from previously excluded dates.
Research-only, fixed five-point reference; no source data mutations."""
import argparse, collections, json, re
from pathlib import Path
from datetime import date
from annual_program_reference_audit import checked_file, accum, summarize
from model.archives import program, results, validate
from entry_market_reference_audit import choose, fixed_models
from odds_trajectory_research import load, stamp, outcome, norm

def normal_live(raw,win):
    for table in raw.get("tables",[]):
        if not table or not table[0] or norm(table[0][0])!="着":continue
        positions={}
        for row in table[1:]:
            if len(row)<3:continue
            f,l=norm(row[0]),norm(row[1])
            if not re.fullmatch("[1-6]",f) or not re.fullmatch("[1-6]",l) or f in positions:return False
            positions[f]=l
        return set(positions)==set("123456") and set(positions.values())==set("123456") and win==positions["1"]+"-"+positions["2"]
    return False

def run(archives,live,prior):
    coverage=collections.defaultdict(collections.Counter)
    scores=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    issues={}
    def count(scopes,key,n=1):
        for s in scopes:coverage[s][key]+=n
    def score(scopes,data,win,yen):
        count(scopes,"valid_races")
        for s in scopes:
            for label,p in fixed_models(data).items():accum(scores[s][label],p,win,yen)
    for day in prior["invalid_archive_dates"]:
        scopes=("all","partial_archive",f"day/{day}")
        folder=archives/day;d=date.fromisoformat(day)
        try:
            m=load(folder/"manifest.json")
            b=program(checked_file(folder,"B",d,m))
            k=results(checked_file(folder,"K",d,m))
            declared=set(m["files"]["K"]["venues"])
            actual={v for v,r in k}
            if not b or not k or {v for v,r in b}!=set(m["files"]["B"]["venues"]) or not actual<=declared:
                raise ValueError("unexpected archive or venue")
            issues[day]={"declared_without_parsed_result":sorted(declared-actual)}
        except (OSError,TypeError,KeyError,ValueError) as e:
            issues[day]={"error":str(e)};continue
        for (v,r),boats in b.items():
            count(scopes,"program_races")
            if (v,r) not in k:
                count(scopes,"no_parsed_result");continue
            lanes,pay,_=k[v,r]
            reason=validate(boats,lanes,pay)
            if reason!="分析対象":
                count(scopes,"excluded/"+reason);continue
            data={i:(x[0],float(x[3])) for i,x in boats.items()}
            if any(not 0<=x[1]<=10 for x in data.values()):
                count(scopes,"invalid_national_rate");continue
            win,yen=next(iter(pay["２連単"].items()))
            score(scopes,data,"-".join(map(str,win)),yen)
    for day in prior["missing_archive_dates"]:
        scopes=("all","live_only",f"day/{day}")
        root=live/day;sch=load(root/"schedule.json")
        if sch.get("date")!=day:
            issues[day]={"error":"schedule not verified"};continue
        for key,meta in sch.get("races",{}).items():
            count(scopes,"program_races")
            try:cut=stamp(f"{day}T{meta['deadline_jst']}:00+09:00")
            except (KeyError,TypeError,ValueError):
                count(scopes,"invalid_cutoff");continue
            raw=load(root/"results"/(key+".json"))
            result=outcome(raw,key,cut)
            if not result or not normal_live(raw,result[0]):
                count(scopes,"no_verified_normal_exacta");continue
            e,reason=choose(root,key,cut,raw)
            if not e:
                count(scopes,reason);continue
            at,source,data=e
            count(scopes,"source/"+source)
            score(scopes,data,*result)
    return dict(policy="annual-program-gap-cohort-v8",production_eligible=False,
                coverage={s:dict(c) for s,c in coverage.items()},
                metrics={s:{m:summarize(c) for m,c in q.items()} for s,q in scores.items()},
                issues=issues,
                limitations=["Only previously excluded dates, no overlap with v6 evaluated dates.",
                    "Partial archives retain all original race-level validation requirements; missing venues not reinstated.",
                    "Live-only cohort requires normal six-boat finish, matching entrant identities, verified pre-cutoff capture and exacta payout; does not require all seven payout markets, so separate source cohort is retained.",
                    "Same fixed reference probabilities, five-point expected fractional tie handling; retrospective, not actual advance predictions.",
                    "No production changes, no invented missing data."])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("archives","live","prior","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--archive-sha",required=True);p.add_argument("--live-sha",required=True)
    a=p.parse_args()
    r=run(a.archives,a.live,load(a.prior))
    r.update(archive_commit=a.archive_sha,live_commit=a.live_sha)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"coverage":r["coverage"],"metrics":r["metrics"].get("all",{})},ensure_ascii=False))
