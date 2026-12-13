"""Historical exacta matrices from the public Turnmark daily JSON.
Non-official reference only. Never label these as observed ten-minute odds.
"""
import collections
import datetime as dt
import gzip
import hashlib
import itertools
import json
import math
import pathlib
import time
import urllib.error
import urllib.request

START=dt.date(2026,1,1)
END=dt.date(2026,12,13)
PAIRS=list(itertools.permutations(range(1,7),2))
SOURCE="https://turnmark.github.io/api/v1"
OUT=pathlib.Path("nirentan_json_archive")
OUT.mkdir(exist_ok=True)

def fetch(day):
    url=f"{SOURCE}/{day.year}/{day:%Y%m%d}.json"
    req=urllib.request.Request(url,headers={"User-Agent":"boatrace-analysis-research/1.0","Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=20) as r:
        raw=r.read(16_000_001)
    if len(raw)>16_000_000:raise ValueError("oversized response")
    return url,raw,json.loads(raw)

def parse(day,data):
    stadiums=data["programs"]["stadiums"]
    if not isinstance(stadiums,dict):raise ValueError("invalid stadiums")
    counts=collections.Counter()
    venues=collections.defaultdict(collections.Counter)
    records={}
    for v,stadium in stadiums.items():
        for r,race in stadium["races"].items():
            vnum,rnum=int(v),int(r)
            if not (1<=vnum<=24 and 1<=rnum<=12):raise ValueError("invalid race identity")
            key=f"{vnum:02}-{rnum:02}"
            if key in records:raise ValueError("duplicate race")
            if race.get("date") not in (None,str(day)):raise ValueError("date mismatch")
            odds=race.get("odds") or {}
            exacta=odds.get("exacta") or {}
            if not isinstance(exacta,dict):raise ValueError("invalid exacta")
            q={};invalid=0;missing=0;null=0
            for a,b in PAIRS:
                k=f"{a}-{b}"
                group=exacta.get(str(a),{})
                if not isinstance(group,dict) or str(b) not in group:
                    q[k]=None;missing+=1;continue
                x=group[str(b)]
                if x is None:q[k]=None;null+=1
                elif type(x) in (int,float) and math.isfinite(x) and x>0:q[k]=x
                else:q[k]=None;invalid+=1
            result=race.get("result") or {}
            payouts=(result.get("payouts") or {}).get("exacta") or []
            valid=30-null-missing-invalid
            status="complete" if valid==30 else ("partial" if valid else "unavailable")
            c=collections.Counter(races=1,valid_quotes=valid,missing_keys=missing,null_quotes=null,invalid_quotes=invalid)
            c[status]+=1
            if len(payouts)==1 and isinstance(payouts[0],dict):
                p=payouts[0];winner=p.get("combination");yen=p.get("amount")
                if winner in q and q[winner] is not None and type(yen) in (int,float) and yen>0:
                    c["payout_comparable"]+=1
                    if abs(q[winner]*100-yen)>1:c["payout_mismatch"]+=1
            counts.update(c);venues[str(vnum)].update(c)
            records[key]=dict(status=status,odds=q,valid_quotes=valid,missing_keys=missing,
                null_quotes=null,invalid_quotes=invalid,payouts=payouts,refunds=result.get("refunds"),
                odds_observed_at=None,timestamp_status="historical_snapshot_unverified")
    return records,dict(counts),{v:dict(c) for v,c in venues.items()}

def save_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    if path.suffix==".gz":
        with gzip.open(temp,"wt",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,separators=(",",":"))
    else:temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)

def main():
    summary=dict(source=SOURCE,requested_range=[str(START),str(END)],research_only=True,
        production_eligible=False,days={},counts={},months={},venues={},
        timestamp_status="historical_snapshot_unverified",notes=["Non-official source; payout comparison is internal, not independent verification.",
        "Not a pre-deadline or 10-minute odds record. Never substitute into prospective backtests."])
    totals=collections.Counter();months=collections.defaultdict(collections.Counter);venues=collections.defaultdict(collections.Counter)
    days=[START+dt.timedelta(days=i) for i in range((END-START).days+1)]
    for day in reversed(days):
        key=str(day);path=OUT/(key+".json.gz")
        try:
            url,raw,data=fetch(day)
            races,counts,vs=parse(day,data)
            row=dict(status="saved",url=url,sha256=hashlib.sha256(raw).hexdigest(),counts=counts,venues=vs)
            save_json(path,dict(date=key,**row,races=races))
            totals.update(counts);months[key[:7]].update(counts)
            for v,c in vs.items():venues[v].update(c)
        except urllib.error.HTTPError as e:
            row=dict(status="http_error",http_status=e.code)
            if e.code in (403,429,503):
                summary["days"][key]=row
                summary["stopped_reason"]=f"HTTP {e.code}; no repeated access"
                break
        except (OSError,ValueError,KeyError,TypeError) as e:
            row=dict(status="error",reason=str(e)[:300])
        summary["days"][key]=row
        if len(summary["days"])%25==0:
            print("PROGRESS",len(summary["days"]),dict(totals),flush=True)
        time.sleep(.2)
    summary.update(counts=dict(totals),months={m:dict(c) for m,c in months.items()},
        venues={v:dict(c) for v,c in venues.items()},attempted_days=len(summary["days"]),
        saved_days=sum(d["status"]=="saved" for d in summary["days"].values()),
        missing_days=[str(d) for d in days if summary["days"].get(str(d),{}).get("status")!="saved"])
    save_json(OUT/"summary.json",summary)
    print("EXACTA_JSON_SUMMARY",json.dumps({k:summary[k] for k in ("attempted_days","saved_days","counts","missing_days")},ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
