"""Frozen program-field diagnostic, not the existing learned entry model.
No learned coefficients, no odds/exhibition/same-day form inputs, no live forecast."""
import argparse, collections, json, math, re
from pathlib import Path
from datetime import date, timedelta
from urllib.parse import urlparse, parse_qs
from odds_trajectory_research import load, stamp, norm, outcome, observations, evaluate, summarize, PAIRS

def boats(entry):
    if entry.get("source_kind")=="official_B_program":
        raw=entry.get("archive_boats",{})
        b={int(k):(v[0],float(v[2])) for k,v in raw.items()}
    else:
        b={}
        for table in entry.get("tables",[])[:1]:
            for row in table:
                if len(row)<8 or not re.fullmatch("[1-6]",norm(row[0])):continue
                m=re.match(r"\s*(\d{4})\s*/\s*([AB][12])\b",str(row[2]))
                if not m:continue
                lane=int(norm(row[0]))
                if lane in b:return {}
                b[lane]=(int(m[1]),float(norm(row[4]).split()[0]))
    if set(b)!=set(range(1,7)) or len({v[0] for v in b.values()})!=6 or any(not math.isfinite(v[1]) or not 0<=v[1]<=10 for v in b.values()):
        return {}
    return b

def ids_result(raw):
    b={}
    for table in raw.get("tables",[]):
        if not table or not table[0] or norm(table[0][0])!="着":continue
        for row in table[1:]:
            if len(row)<3 or not re.fullmatch("[1-6]",norm(row[1])):continue
            m=re.match(r"\s*(\d{4})\b",norm(row[2]))
            if not m:return {}
            i=int(norm(row[1]))
            if i in b:return {}
            b[i]=int(m[1])
        break
    return b

def entry_valid(e,key,cut):
    try:
        if e.get("status")!="saved" or e.get("page")!="racelist":return None
        at=stamp(e["fetched_at"])
        if not at<cut or at.date() not in (cut.date(),cut.date()-timedelta(days=1)):return None
        if e.get("deadline") and stamp(e["deadline"])!=cut:return None
        u=urlparse(e["source"])
        if e.get("source_kind")=="official_B_program":
            if not e.get("sha256") or not u.path.lower().endswith(f"/b{cut:%y%m%d}.lzh"):return None
        else:
            q=parse_qs(u.query)
            if not u.path.endswith("/racelist") or q.get("hd")!=[cut.strftime("%Y%m%d")] or int(q["jcd"][0])!=int(key[:2]) or int(q["rno"][0])!=int(key[3:]):return None
        b=boats(e)
        return (at,b) if b else None
    except (KeyError,ValueError,TypeError,IndexError,AttributeError):return None

def choose(root,key,cut,raw):
    rows=[]
    for name in ("morning_entries","recovery_entries","archive_entries"):
        q=entry_valid(load(root/name/(key+".json")),key,cut)
        if q:rows.append((q[0],name,q[1]))
    if not rows:return None,"no_valid_program_capture"
    ids=ids_result(raw)
    # The result is only used to verify identity, never to calculate probabilities.
    if len(ids)!=6:return None,"result_identity_unavailable"
    if any({i:x[0] for i,x in b.items()}!=ids for _,_,b in rows):return None,"identity_conflict"
    return min(rows,key=lambda x:x[0]),None

def pair_probs(weights):
    total=sum(weights.values())
    return {k:weights[int(k[0])]/total*weights[int(k[2])]/(total-weights[int(k[0])]) for k in PAIRS}

def fixed_models(b):
    # Deliberately arbitrary fixed diagnostic baselines; not fitted on any result.
    lane={i:7-i for i in range(1,7)}
    return {"uniform":pair_probs({i:1 for i in lane}),
            "lane_only":pair_probs(lane),
            "national_rate_only":pair_probs({i:max(b[i][1],1.0) for i in lane}),
            "lane_national":pair_probs({i:lane[i]*max(b[i][1],1.0) for i in lane})}

def run(root,days):
    coverage=collections.defaultdict(collections.Counter)
    records=collections.defaultdict(lambda:collections.defaultdict(list))
    for day in days:
        base=root/day
        schedule=load(base/"schedule.json")
        if schedule.get("date")!=day:continue
        for key,meta in schedule.get("races",{}).items():
            scopes=("all",f"day/{day}","period/early" if day<"2026-12-14" else "period/pilot",f"venue/{key[:2]}")
            for scope in scopes:coverage[scope]["scheduled"]+=1
            try:cut=stamp(f"{day}T{meta['deadline_jst']}:00+09:00")
            except (KeyError,TypeError,ValueError):continue
            raw=load(base/"results"/(key+".json"))
            result=outcome(raw,key,cut)
            if not result:continue
            for scope in scopes:coverage[scope]["valid_settlement"]+=1
            e,reason=choose(base,key,cut,raw)
            if not e:
                for scope in scopes:coverage[scope][reason]+=1
                continue
            at,src,b=e
            models=fixed_models(b)
            for scope in scopes:
                coverage[scope]["valid_program"]+=1
                coverage[scope]["source/"+src]+=1
                coverage[scope]["before_8am"]+=int(at.date()<cut.date() or at.hour<8)
                for name,p in models.items():records[scope]["program/"+name].append(evaluate(p,*result))
            obs=observations(base,key,cut)
            for label in ("early_observed_60plus","converted_20","converted_15","converted_10","converted_8"):
                if label not in obs or at>obs[label][0]:continue
                for scope in scopes:
                    coverage[scope]["program_before_market_capture/"+label]+=1
                    for name,p in {**models,"market":obs[label][2]}.items():
                        records[scope]["common/"+label+"/"+name].append(evaluate(p,*result))
    # Focus on probability quality and coverage; no selection/tuning of betting rules.
    def score(rows):
        z=summarize(rows)
        return {k:z[k] for k in ("n","hits","hit_pct","mean_winner_rank","mean_logloss","mean_brier")}
    return dict(policy="fixed-program-field-reference-v1",retrospective=True,production_eligible=False,
                coverage={k:dict(v) for k,v in coverage.items()},
                metrics={k:{m:score(v) for m,v in q.items()} for k,q in records.items()},
                limitations=["No learned prior-day history, no exhibition, odds or same-day form used in program baselines.",
                    "Program captured before the stored market snapshot does not prove pre-sale or initial publication.",
                    "Fixed lane weights 6..1 and national win rates are simple untrained diagnostic references; no optimization.",
                    "Missing program records and rider conflicts retained in coverage; common cohorts only.",
                    "Retrospective program baselines are not saved historical predictions."])
if __name__=="__main__":
    assert abs(sum(pair_probs({i:1 for i in range(1,7)}).values())-1)<1e-10
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--days",nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-sha",required=True)
    a=p.parse_args()
    report=run(a.root,a.days)
    report["source_commit"]=a.source_sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"coverage":report["coverage"].get("all",{}),"metrics":report["metrics"].get("all",{})},ensure_ascii=False))
