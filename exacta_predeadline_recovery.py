"""One-shot recovery audit for historical exacta snapshots. Keep provenance and never infer ordered odds."""
import collections as C
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
from pathlib import Path
import urllib.request
import urllib.error
from nirentan_annual import git, PAIRS
from nirentan_marginal import blobs,time

OUT=Path("exacta_predeadline_recovery");OUT.mkdir(exist_ok=True)
KEYS={f"{a}-{b}" for a,b in PAIRS}
def valid(q):
    return isinstance(q,dict) and set(q)==KEYS and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in q.values())
def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n")
def main():
    ref=git("rev-parse","origin/boatrace-live").decode().strip()
    paths=[p for p in git("ls-tree","-r","--name-only",ref,"live").decode().splitlines()
        if re.fullmatch(r"live/2026-\d\d-\d\d/timed/\d\d-\d\d/\d{4}-\d\d\.json",p) and p.split("/")[1]<="2026-12-13"]
    counts=C.Counter();daily=C.defaultdict(dict)
    for path,row in blobs(ref,paths):
        counts["timed_files"]+=1
        if not isinstance(row,dict):counts["invalid_json"]+=1;continue
        day,_,race,filename=path.split("/")[1:]
        page=row.get("pages",{}).get("odds2tf",{})
        if not isinstance(page,dict) or not page:counts["no_odds2tf"]+=1;continue
        x=page.get("exacta")
        # Older JSON may use an explicit ordered market field; never treat a 15-key matrix as exacta.
        if not isinstance(x,dict):
            if valid(page.get("odds")) and page.get("market") in ("exacta","2連単"):
                x=page
            else:counts["legacy_no_ordered_matrix"]+=1;continue
        if not valid(x.get("odds")):counts["incomplete_exacta"]+=1;continue
        cut=time(row.get("deadline"));at=time(x.get("fetched_at") or page.get("fetched_at"))
        pub=time(x.get("publisher_at") or page.get("publisher_at"))
        if not cut or not at or not pub or not pub<=at<cut or x.get("closing") or at.date().isoformat()!=day:
            counts["unverified_time"]+=1;continue
        minutes=(cut-at).total_seconds()/60
        counts["verified_complete"]+=1
        if minutes>=10:counts["at_least_10min"]+=1
        daily[day][race+"/"+filename]=dict(race=race,deadline=cut.isoformat(),fetched_at=at.isoformat(),publisher_at=pub.isoformat(),
            seconds_to_deadline=(cut-at).total_seconds(),odds=x["odds"],source_path=path,source_sha=ref)
    for day,rows in daily.items():save(OUT/(day+".json"),dict(date=day,races=rows))
    probes=[]
    # Probe documented public endpoints only; no mass requests until the schema/time provenance is established.
    for day in ("2026-01-01","2026-05-18","2026-09-01","2026-12-12","2026-12-13"):
        d=dt.date.fromisoformat(day)
        for source,url in (
            ("boatraceodds",f"https://lamrongol.github.io/BoatraceOdds/v3/2026/{d:%Y%m%d}.json"),
            ("boatracecsv",f"https://boatracecsv.github.io/data/previews/od2/{d:%Y/%m/%d}.csv")):
            if any(p["source"]==source and p.get("http_status") in (403,429,503) for p in probes):continue
            row=dict(source=source,date=day,url=url)
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"boatrace-analysis-research/1.0"})
                with urllib.request.urlopen(req,timeout=15) as r:raw=r.read(8_000_001)
                if len(raw)>8_000_000:raise ValueError("oversized")
                row.update(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
                if source=="boatracecsv":
                    reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
                    fields=reader.fieldnames or []
                    row["columns"]=fields
                    sample=next(reader,None)
                    row["sample_time_fields"]={k:v for k,v in (sample or {}).items() if k and re.search("時刻|日時|締切|レースコード|取得",k)}
                    row["row_count"]=int(sample is not None)+sum(1 for _ in reader)
                    row["exacta_columns"]=[k for k in fields if re.search(r"2連単|２連単|exacta",k,re.I)]
                else:
                    data=json.loads(raw)
                    shapes=C.Counter();example={}
                    def visit(x,path="",depth=0):
                        if depth>10:return
                        if isinstance(x,dict):
                            for k,v in x.items():
                                if re.search(r"exacta|odds|time|deadline|updated|capture|snapshot|2連単",str(k),re.I):
                                    key=(path+"/"+str(k));shapes[key]+=1
                                    if key not in example and len(example)<60:
                                        example[key]=v if isinstance(v,(str,int,float,bool,type(None))) else list(v)[:8] if isinstance(v,dict) else {"length":len(v)}
                                visit(v,path+"/"+("*" if str(k).isdigit() else str(k)),depth+1)
                        elif isinstance(x,list):
                            for v in x[:3]:visit(v,path+"/*",depth+1)
                    visit(data)
                    row["root_keys"]=list(data)[:30] if isinstance(data,dict) else ["array"]
                    row["schema_examples"]={k:str(v)[:180] for k,v in example.items()}
                row["status"]="schema_inspected_not_certified"
                # Retain raw sample as evidence, clearly separate from verified internal snapshots.
                name=f"probe-{source}-{day}."+("csv" if source=="boatracecsv" else "json")
                (OUT/name).write_bytes(raw)
            except urllib.error.HTTPError as e:row.update(status="http_error",http_status=e.code)
            except (OSError,ValueError,TypeError,KeyError) as e:row.update(status="error",reason=str(e)[:200])
            probes.append(row)
            print("SOURCE_PROBE",json.dumps(row,ensure_ascii=False),flush=True)
    result=dict(source_sha=ref,counts=dict(counts),recovered_days=len(daily),probes=probes,
      limits=["Only explicit ordered 30-combination matrices with validated predeadline timestamps are recovered.",
      "External source probes are not imported until time and schema validation.",
      "No closing odds, inferred odds or fabricated timestamps. No production changes."])
    save(OUT/"summary.json",result)
    print("RECOVERY_SUMMARY",json.dumps({k:v for k,v in result.items() if k!="probes"},ensure_ascii=False))
if __name__=="__main__":main()
