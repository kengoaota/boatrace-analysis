"""Audit already archived exacta snapshots, no network re-download.
Keep time labels as reported by source, distinguish scheduled cutoff from actual cutoff."""
import collections as C
import datetime as dt
import gzip
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
from model import archives as ar
from nirentan_annual import git, read, obj, PAIRS

OUT=Path("exacta_history_recovered");OUT.mkdir(exist_ok=True)
KEYS={f"{a}-{b}" for a,b in PAIRS}
def clock(x):
    if not isinstance(x,str):return None
    m=re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?",x.strip())
    if not m:return None
    h,mn,s=map(int,(m[1],m[2],m[3] or "0"))
    return h*3600+mn*60+s if h<24 and mn<60 and s<60 else None
def odds(raw):
    if not isinstance(raw,dict):return {}
    out={}
    for k,v in raw.items():
        m=re.fullmatch(r"([1-6])[-=→_－−]([1-6])",str(k).strip()) or re.fullmatch(r"([1-6])([1-6])",str(k).strip())
        if not m or m[1]==m[2]:continue
        if type(v) not in (int,float,str):continue
        try:n=float(v)
        except ValueError:continue
        if math.isfinite(n) and n>0:out[m[1]+"-"+m[2]]=n
    return out
def schedule(source):
    result={};venue=None
    for raw in source.splitlines():
        if v:=ar.B_VENUE.match(raw):venue=int(v[1]);continue
        line=raw.translate(ar.DIGITS).strip()
        m=ar.B_RACE.match(line)
        if not m or venue is None:continue
        # Official B-file cutoff must be explicitly labelled, not just an arbitrary time.
        t=re.search(r"締切予定(?:時刻)?\s*[:：]?\s*(\d{1,2}:\d{2})",line)
        if t:result[f"{venue:02}-{int(m[1]):02}"]=t[1]
    return result
def main():
    hist=git("rev-parse","origin/odds-history-import").decode().strip()
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live")]
    ix={r:set(git("ls-tree","-r","--name-only",r,"raw" if r!=refs[2] else "live").decode().splitlines()) for r in refs}
    paths=[p for p in git("ls-tree","-r","--name-only",hist,"historical-odds").decode().splitlines() if re.fullmatch(r"historical-odds/2026-\d\d-\d\d\.json\.gz",p)]
    counts=C.Counter();monthly=C.defaultdict(C.Counter);samples=[];day_counts={}
    with tempfile.TemporaryDirectory() as tmp:
        bpath=Path(tmp)/"b.lzh"
        for path in sorted(paths):
            day=Path(path).name[:10];d=dt.date.fromisoformat(day);c=C.Counter()
            manifest=obj(hist,path.replace(".json.gz",".manifest.json"))
            raw=read(hist,path)
            if hashlib.sha256(raw).hexdigest()!=manifest.get("sha256"):raise ValueError("hash mismatch "+day)
            data=json.loads(gzip.decompress(raw));scheduled={}
            sp=f"live/{day}/schedule.json"
            if sp in ix[refs[2]]:
                s=obj(refs[2],sp)
                for key,r in s.get("races",{}).items():
                    if r.get("deadline_status")=="official_index" and clock(r.get("deadline_jst")) is not None:
                        scheduled[key]=(r["deadline_jst"],"official_pay_index")
            bp=f"raw/{day}/B{d:%y%m%d}.lzh"
            ref=next((r for r in refs[:2] if bp in ix[r]),None)
            if ref:
                binary=read(ref,bp);mp=f"raw/{day}/manifest.json"
                if mp in ix[ref]:
                    sha=obj(ref,mp).get("files",{}).get("B",{}).get("sha256")
                    if sha and hashlib.sha256(binary).hexdigest()!=sha:raise ValueError("B hash mismatch")
                bpath.write_bytes(binary)
                for key,t in schedule(ar.text(bpath)).items():scheduled.setdefault(key,(t,"official_B_scheduled_cutoff"))
            records={}
            for r in data.get("races",[]):
                if r.get("date")!=day:raise ValueError("identity mismatch")
                key=f"{int(r['venue']):02}-{int(r['race']):02}"
                if key in records:raise ValueError("duplicate race")
                c["races"]+=1;series=r.get("series",{}).get("umatan",{}).get("observations",[])
                deadline,cutoff_source=scheduled.get(key,(None,None))
                cut=clock(deadline)
                if cut is not None:c["races_with_official_cutoff"]+=1
                observations=[];selected={};complete_pre=0
                for x in series:
                    c["observations"]+=1
                    label=x.get("time");q=odds(x.get("odds"))
                    if len(samples)<12:samples.append(dict(label=label,source_race_time=r.get("source_race_time"),cutoff=deadline,raw_keys=list((x.get("odds") or {}).keys())[:4],raw_values=list((x.get("odds") or {}).values())[:4]))
                    if set(q)!=KEYS:c["partial_or_unparsed"]+=1;continue
                    c["complete_matrices"]+=1
                    if x.get("final") or label=="最終":c["complete_final"]+=1;continue
                    obs=clock(label)
                    if obs is None or cut is None:c["complete_without_comparable_clock"]+=1;continue
                    delta=cut-obs
                    if not 0<delta<=7200:c["complete_outside_predeadline_window"]+=1;continue
                    c["complete_before_scheduled_cutoff"]+=1;complete_pre+=1
                    record=dict(source_time_label=label,source_reported_clock=label,official_scheduled_cutoff=deadline,
                      cutoff_source=cutoff_source,seconds_before_scheduled_cutoff=delta,odds=q,
                      provenance="third_party_reported_time_not_independently_verified",source="https://kyoteiodds.com")
                    observations.append(record)
                    for minutes in (5,10,15,20):
                        # Minute labels are minute-resolution; not exact capture times.
                        if minutes*60<=delta<(minutes+1)*60:
                            slot=str(minutes)
                            if slot not in selected or delta<selected[slot]["seconds_before_scheduled_cutoff"]:selected[slot]=record
                if complete_pre:c["races_with_complete_predeadline"]+=1
                for slot in selected:c["races_slot_"+slot]+=1
                records[key]=dict(source_race_time=r.get("source_race_time"),official_scheduled_cutoff=deadline,
                    cutoff_source=cutoff_source,observations=observations,slots=selected)
            day_counts[day]=dict(c);counts.update(c);monthly[day[:7]].update(c)
            (OUT/(day+".json.gz")).write_bytes(gzip.compress(json.dumps(dict(date=day,source_sha=hist,source_archive_sha256=manifest["sha256"],races=records),ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
    out=dict(source_sha=hist,official_refs=refs,days=len(paths),counts=dict(counts),months={k:dict(v) for k,v in monthly.items()},daily=day_counts,
      limitations=["Only stored observations. No new external requests.", "Third-party source time labels are not independent proof of capture timestamp.",
        "Official B schedule is planned cutoff, not necessarily actual cutoff. No closing odds substituted.",
        "Five/ten-minute buckets are minute-resolution reported clock comparisons; not production-verified snapshots."])
    (OUT/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print("HISTORY_SAMPLE",json.dumps(samples,ensure_ascii=False),flush=True)
    print("HISTORY_SUMMARY",json.dumps({k:v for k,v in out.items() if k!="daily"},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
