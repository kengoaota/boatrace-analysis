"""Incremental exacta archive audit. Preserve original files and quote provenance."""
import collections as C
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import urllib.error
from nirentan_json_archive import fetch, parse, save_json
from nirentan_annual import collect, git, START, END

BASE=Path("audit_input")
OUT=Path("nirentan_audit")
OUT.mkdir(exist_ok=True)
PATCH=OUT/"patch"
PATCH.mkdir(exist_ok=True)

def load(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt",encoding="utf-8") as f:return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))

def valid(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0

def key(t):return "-".join(map(str,t))

def main():
    old=load(BASE/"summary.json")
    missing=old["missing_days"]
    patches={};attempts={}
    for day in missing:
        d=dt.date.fromisoformat(day)
        try:
            url,raw,data=fetch(d)
            races,counts,vs=parse(d,data)
            if not races:raise ValueError("empty race set")
            row=dict(date=day,status="saved",url=url,sha256=hashlib.sha256(raw).hexdigest(),counts=counts,venues=vs,races=races)
            save_json(PATCH/(day+".json.gz"),row);patches[day]=row
            attempts[day]=dict(status="saved",counts=counts)
        except urllib.error.HTTPError as e:
            attempts[day]=dict(status="http_error",code=e.code)
            if e.code in (403,429,503):break
        except (OSError,ValueError,TypeError,KeyError) as e:
            attempts[day]=dict(status="error",reason=str(e)[:300])
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live")]
    days,official=collect(refs[:2],refs[2],START,END)
    closing_path=Path("closing_input/nirentan_closing.json")
    closing=load(closing_path) if closing_path.exists() else {}
    closing_races=closing.get("races",{})
    c=C.Counter();months=C.defaultdict(C.Counter);venues=C.defaultdict(C.Counter)
    discrepancies=[];closing_c=C.Counter();recovered_days=[]
    seen=set()
    for p in sorted(BASE.glob("*.json.gz")):
        day=p.name[:10]
        if day in seen:raise ValueError("duplicate date")
        seen.add(day)
    for day in sorted(seen|set(patches)):
        data=patches.get(day) or load(BASE/(day+".json.gz"))
        if data["date"]!=day:raise ValueError("date mismatch")
        for race,x in data["races"].items():
            v,r=map(int,race.split("-"))
            q=x["odds"]
            n=sum(valid(z) for z in q.values())
            a=C.Counter(races=1,valid_quotes=n)
            a["complete" if n==30 else "partial" if n else "unavailable"]+=1
            if len(q)!=30:raise ValueError("wrong matrix size")
            off=official.get(day,{}).get((v,r))
            if off:
                t,y=off;t=key(t)
                a["official_normal_overlap"]+=1
                ps=x.get("payouts") or []
                p=ps[0] if len(ps)==1 and isinstance(ps[0],dict) else None
                quote=q.get(t)
                payout_match=p is not None and p.get("combination")==t and p.get("amount")==y
                if p is None:a["source_payout_missing_or_multiple"]+=1
                elif not payout_match:
                    if p.get("combination")!=t:a["source_winner_mismatch"]+=1
                    else:a["source_payout_amount_mismatch"]+=1
                else:a["source_payout_matches_official"]+=1
                if valid(quote):
                    a["official_quote_comparable"]+=1
                    odds_match=abs(100*quote-y)<=1
                    if odds_match:
                        a["official_quote_match"]+=1
                        if n==30 and payout_match:a["complete_and_official_consistent"]+=1
                    else:
                        a["official_quote_mismatch"]+=1
                        a["quote_above_official" if 100*quote>y else "quote_below_official"]+=1
                        if payout_match:a["quote_only_mismatch"]+=1
                        if len(discrepancies)<10000:discrepancies.append(dict(date=day,race=race,official_winner=t,official_yen=y,source_payout=p,winning_quote=quote,refunds=x.get("refunds")))
                else:a["official_winning_quote_missing"]+=1
            else:a["no_strict_official_match"]+=1
            c.update(a);months[day[:7]].update(a);venues[str(v)].update(a)
    # Official closing capture is an independent source. Never fill mixed-timestamp matrices.
    if closing.get("date"):
        day=closing["date"]
        for race,x in closing_races.items():
            q=x.get("odds") or {}
            n=sum(valid(z) for z in q.values())
            if not x.get("closing") or len(q)!=30:continue
            closing_c["matrices"]+=1;closing_c["valid_quotes"]+=n
            closing_c["complete" if n==30 else "partial" if n else "unavailable"]+=1
            if day not in seen and day not in patches:closing_c["fallback_only_matrices"]+=1
            off=official.get(day,{}).get(tuple(map(int,race.split("-"))))
            if off and valid(q.get(key(off[0]))):
                closing_c["official_quote_comparable"]+=1
                if abs(q[key(off[0])]*100-off[1])<=1:closing_c["official_quote_match"]+=1
                else:closing_c["official_quote_mismatch"]+=1
        save_json(OUT/"official_closing_reference.json",closing)
    result=dict(research_only=True,production_eligible=False,baseline_run=49127543825,
        official_closing_run=49120557087,official_input_sha=refs,
        baseline_missing_days=missing,patch_attempts=attempts,
        saved_days=len(seen|set(patches)),remaining_missing_days=sorted(set(missing)-set(patches)),
        counts=dict(c),months={k:dict(v) for k,v in months.items()},venues={k:dict(v) for k,v in venues.items()},
        official_normal_total=sum(map(len,official.values())),official_closing_separate=dict(closing_c),
        timestamp_status="historical_snapshot_unverified",
        limitations=["No mixed-source or mixed-time matrix completion. Official closing kept separately.",
        "Winning quote agreement does not independently verify the other 29 quotes.",
        "Strict normal-race official matching excludes refunds and abnormal outcomes.",
        "No verified 10-minute quote history; no prospective odds-based evaluation."])
    save_json(OUT/"summary.json",result);save_json(OUT/"discrepancies.json.gz",discrepancies)
    print("AUDIT_SUMMARY",json.dumps({k:result[k] for k in ("patch_attempts","saved_days","remaining_missing_days","counts","official_normal_total","official_closing_separate")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
