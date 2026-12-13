"""December exacta odds patch, preserving prior complete matrices and provenance."""
import collections as C
import datetime as dt
import gzip
import json
import math
from pathlib import Path
import subprocess
import time
from nirentan_annual import collect, git
from nirentan_closing import parse_ordered, selftest, EXPECTED
from collect_live import request, stamp
from odds_metadata import odds_metadata
from stable_transport import allowed

START=dt.date(2026,12,1)
END=dt.date(2026,12,13)
OUT=Path("nirentan_december")
OUT.mkdir(exist_ok=True)
BASE=Path("baseline")
CLOSING=Path("audit/official_closing_reference.json")

def load(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt",encoding="utf8") as f:return json.load(f)
    return json.loads(path.read_text(encoding="utf8"))

def save(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf8")
    tmp.replace(path)

def count(row):
    q=row.get("odds") or {}
    if set(q)!=EXPECTED:return 0
    return sum(type(v) in (float,int) and math.isfinite(v) and v>0 for v in q.values())

def classify(row):
    n=count(row)
    return "complete" if n==30 else "partial" if n else "unavailable"

def main():
    selftest()
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live")]
    _,official=collect(refs[:2],refs[2],START,END)
    prior=load(CLOSING)
    summary=dict(range=[str(START),str(END)],input_sha=refs,base_run=49127543825,
        audit_run=49128131683,days={},research_only=True,production_eligible=False,
        note="Historical snapshot timing unverified; official closing separately labeled. No 10-minute inference.")
    total=C.Counter()
    for i in range((END-START).days+1):
        day=START+dt.timedelta(days=i);s=str(day)
        p=BASE/(s+".json.gz")
        raw=load(p) if p.exists() else {}
        json_rows=raw.get("races",{})
        # The prior audit found 404 on Dec 1/13; do not repeat failed daily JSON requests.
        old_close=prior.get("races",{}) if prior.get("date")==s else {}
        try:
            schedule=json.loads(git("show",refs[2]+f":live/{s}/schedule.json"))["races"]
            if not isinstance(schedule,dict) or not schedule:raise ValueError("empty schedule")
            universe=set(schedule);schedule_status="saved_schedule"
        except (subprocess.CalledProcessError,ValueError,KeyError):
            universe=set(json_rows)|set(old_close)|{f"{v:02}-{r:02}" for v,r in official[s]}
            schedule_status="partial_universe_no_schedule"
        rows={};stats=C.Counter(scheduled=len(universe))
        for key in sorted(universe):
            v,r=map(int,key.split("-"))
            a=dict(json_rows.get(key) or {});b=dict(old_close.get(key) or {})
            a.update(source_kind="third_party_historical",timestamp_status="historical_snapshot_unverified")
            b.update(source_kind="official_closing",timestamp_status="closing")
            if not b.get("closing"):b={}
            # Whole matrices only; never merge individual odds across sources or times.
            best=max((a,b),key=lambda x:(count(x),x.get("source_kind")=="official_closing"))
            normal=official.get(s,{}).get((v,r))
            n=count(best);stats["before_"+classify(best)]+=1;stats["before_quotes"]+=n
            # Preserve complete matrices; for incomplete abnormal races retain partial and don't requery.
            should_fetch=n==0 or (n<30 and normal is not None)
            if should_fetch and allowed():
                stats["requests"]+=1
                try:
                    doc,received,url=request("odds2tf",day,v,r)
                    final,updated=odds_metadata(doc)
                    if not final:raise ValueError("not explicitly labeled closing")
                    odds=parse_ordered(doc)
                    new=dict(odds=odds,closing=True,source_kind="official_closing",
                        timestamp_status="closing",source=url,fetched_at=stamp(received),publisher_label=updated)
                    if count(new)>n or (count(new)==n and count(new)>0 and best.get("source_kind")!="official_closing"):
                        best=new;stats["improved"]+=int(count(new)>n)
                except (ValueError,OSError) as e:
                    stats["errors"]+=1
                    best=dict(best,patch_error=str(e)[:220])
                time.sleep(.35)
            elif should_fetch:
                stats["deferred"]+=1
            best=dict(best,status=classify(best),valid_quotes=count(best))
            rows[key]=best
            stats[best["status"]]+=1;stats["valid_quotes"]+=count(best)
            if normal:
                t,y=normal;quote=(best.get("odds") or {}).get("-".join(map(str,t)))
                if type(quote) in (int,float) and math.isfinite(quote) and quote>0:
                    stats["official_winner_comparable"]+=1
                    stats["official_winner_match" if abs(quote*100-y)<=1 else "official_winner_mismatch"]+=1
            if best.get("source_kind")=="official_closing" and count(best):
                stats["official_closing_races"]+=1
            if best.get("source_kind")=="third_party_historical" and count(best):
                stats["historical_races"]+=1
            # Checkpoint each request; preserve originals in prior artifacts.
            if should_fetch and stats["requests"]%10==0:
                save(OUT/(s+".json"),dict(date=s,schedule_status=schedule_status,races=rows))
        save(OUT/(s+".json"),dict(date=s,schedule_status=schedule_status,races=rows))
        summary["days"][s]=dict(stats,schedule_status=schedule_status)
        total.update(stats);summary["totals"]=dict(total)
        save(OUT/"summary.json",summary)
        print("DEC_DAY",s,json.dumps(dict(stats)),flush=True)
    print("DEC_SUMMARY",json.dumps(summary["totals"]),flush=True)
if __name__=="__main__":main()
