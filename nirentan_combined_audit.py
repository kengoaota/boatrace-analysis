"""Combined descriptive audit: grade, lane, composition, equipment and market.
Annual historical odds and verified pre-cutoff page observations are kept separate."""
import collections as C
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from model import archives as ar
from nirentan_annual import git,read,obj,START,END,PAIRS
from nirentan_marginal import blobs,time
from nirentan_gender_audit import download_rosters
from nirentan_december_backtest import load,matrix
from nirentan_market_balance import normalize

GRADE={"A1":4,"A2":3,"B1":2,"B2":1}
MIN_N=100

def observations(ref):
    # All available stored observations, but select exactly the latest at/before cutoff-10m.
    paths=[p for p in git("ls-tree","-r","--name-only",ref,"live").decode().splitlines()
      if re.fullmatch(r"live/2026-\d\d-\d\d/(?:exhibition_live|timed)/\d\d-\d\d/\d{4}(?:-\d\d)?\.json",p)
      and p.split("/")[1]<=str(END)]
    best={};coverage=C.Counter()
    for path,raw in blobs(ref,paths):
        if not isinstance(raw,dict):continue
        day,_,key,_=path.split("/")[1:]
        x=raw.get("pages",{}).get("beforeinfo",{})
        at=time(x.get("fetched_at"));cut=time(raw.get("deadline") or x.get("deadline"))
        if not at or not cut or at.date().isoformat()!=day or cut.date().isoformat()!=day or x.get("status")!="saved" or not cut-dt.timedelta(minutes=20)<=at<=cut-dt.timedelta(minutes=10):continue
        try:
            p=x["preview"];bs=p["boats"];ts={int(b["boat"]):float(b["exhibition_time"]) for b in bs}
            if set(ts)!=set(range(1,7)) or not all(math.isfinite(v) and 5<v<9 for v in ts.values()):continue
            sts={}
            for b in bs:
                s=str(b.get("exhibition_st_raw",""))
                if re.fullmatch(r"\.\d{2}",s):sts[int(b["boat"])]=float(s)
            k=(day,key)
            if k not in best or at>best[k][0]:
                best[k]=(at,ts,sts,p.get("weather",{}),bool(p.get("weather_timestamp_verified")))
        except (KeyError,TypeError,ValueError):continue
    return best,dict(available_files=len(paths),matched_races=len(best))

def report(c):
    n=c["n"]
    out=dict(c,win_pct=100*c["wins"]/n,top2_pct=100*c["top2"]/n)
    if c["market_n"]:
        m=c["market_n"]
        out.update(market_first_pct=100*c["market_first"]/m,market_actual_first_pct=100*c["market_actual_first"]/m,
                   market_gap_pt=100*(c["market_actual_first"]-c["market_first"])/m)
    return out

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live")]
    idx={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs[:2]}
    preview,preview_meta=observations(refs[2])
    coverage=C.Counter();annual=C.defaultdict(C.Counter);recent=C.defaultdict(C.Counter)
    # Aggregate diagnostic bins fixed before reading results. Never use final odds for live prediction.
    with tempfile.TemporaryDirectory() as tmp:
        roster,roster_meta=download_rosters(tmp)
        path=Path(tmp)/"archive.lzh"
        for i in range((END-START).days+1):
            d=START+dt.timedelta(days=i);day=str(d)
            def unpack(kind,parser):
                name=f"raw/{day}/{kind}{d:%y%m%d}.lzh"
                ref=next((r for r in refs[:2] if name in idx[r]),None)
                if not ref:return None
                raw=read(ref,name);m=f"raw/{day}/manifest.json"
                if m in idx[ref]:
                    sha=obj(ref,m).get("files",{}).get(kind,{}).get("sha256")
                    if sha and hashlib.sha256(raw).hexdigest()!=sha:raise ValueError("checksum "+name)
                path.write_bytes(raw);return parser(ar.text(path))
            programs=unpack("B",ar.program);results=unpack("K",ar.results)
            if programs is None or results is None:coverage["missing_archive_days"]+=1;continue
            op=Path("baseline")/(day+".json.gz")
            odds=load(op).get("races",{}) if op.exists() else {}
            for key,(lanes,pay,_) in results.items():
                coverage["listed"]+=1
                if key not in programs or ar.validate(programs[key],lanes,pay)!="分析対象":coverage["excluded"]+=1;continue
                b=programs[key];g={l:b[l][2] for l in range(1,7)}
                if any(x not in GRADE for x in g.values()):coverage["unknown_grade"]+=1;continue
                coverage["verified"]+=1
                now=roster[int(d.month>=7)]
                sex={l:now.get(b[l][0],roster[0].get(b[l][0]) if d.month>=7 else None) for l in g}
                comp="unknown" if None in sex.values() else "mixed" if len(set(sex.values()))==2 else "female_only" if sex[1]=="F" else "male_only"
                coverage["composition_"+comp]+=1
                k=f"{key[0]:02}-{key[1]:02}"
                q=matrix(odds.get(k,{}))
                mass=None;gap=None
                if q:
                    p=normalize(q);mass={l:sum(v for t,v in p.items() if t[0]==l) for l in g}
                    z=sorted(q.values());r=z[1]/z[0];gap="close" if r<1.2 else "middle" if r<2 else "concentrated"
                    coverage["historical_market_complete"]+=1
                pv=preview.get((day,k))
                if pv:coverage["matched_exhibition"]+=1
                for l in g:
                    won=int(lanes[l][1]==1);top2=int(lanes[l][1] in (1,2))
                    motor="top2" if sum(b[j][5]>b[l][5] for j in g)<2 else "other"
                    ability="top2" if sum(b[j][3]>b[l][3] for j in g)<2 else "other"
                    rel="lower" if any(GRADE[g[j]]>GRADE[g[l]] for j in g if j!=l) else "highest_or_tied"
                    def add(store,group,include_market=False):
                        c=store[group];c.update(n=1,wins=won,top2=top2)
                        if include_market and mass is not None:
                            c.update(market_n=1,market_first=mass[l],market_actual_first=won)
                    add(annual,f"grade_lane/{g[l]}/{l}",True)
                    add(annual,f"grade_lane_motor/{g[l]}/{l}/{motor}",True)
                    add(annual,f"grade_lane_ability/{g[l]}/{l}/{ability}",True)
                    if comp!="unknown":
                        add(annual,f"grade_lane_composition/{g[l]}/{l}/{comp}",True)
                        if comp=="mixed":
                            add(annual,f"grade_lane_mixed_sex/{g[l]}/{l}/{sex[l]}",True)
                    if l==1:
                        add(annual,f"lane1_relative_grade/{g[l]}/{rel}",True)
                        add(annual,f"lane1_grade_ability_motor/{g[l]}/{ability}/{motor}",True)
                        if gap:add(annual,f"lane1_grade_market_gap/{g[l]}/{gap}",True)
                    if not pv:continue
                    at,ts,sts,weather,wverified=pv
                    rank="top2" if sum(ts[j]<ts[l] for j in g)<2 else "other"
                    add(recent,f"grade_lane_exhibition/{g[l]}/{l}/{rank}")
                    if l==1:add(recent,f"lane1_grade_exhibition/{g[l]}/{rank}")
                    if len(sts)==6:
                        sr="top2" if sum(sts[j]<sts[l] for j in g)<2 else "other"
                        add(recent,f"grade_lane_st/{g[l]}/{l}/{sr}")
                    if l==1 and wverified:
                        wind=weather.get("wind_m_s");wave=weather.get("wave_cm")
                        if type(wind) in (int,float) and math.isfinite(wind) and wind>=0:
                            add(recent,f"lane1_grade_wind/{g[l]}/"+("0-2" if wind<3 else "3-5" if wind<6 else "6+"))
                        if type(wave) in (int,float) and math.isfinite(wave) and wave>=0:
                            add(recent,f"lane1_grade_wave/{g[l]}/"+("0-2" if wave<3 else "3-5" if wave<6 else "6+"))
                    if l==1 and not wverified:coverage["weather_timestamp_unverified"]+=1
    out=dict(research_only=True,source_sha=refs,range=[str(START),str(END)],coverage=dict(coverage),preview_coverage=preview_meta,roster=roster_meta,
        annual={k:report(v) for k,v in annual.items()},recent={k:report(v) for k,v in recent.items()},
        limitations=["Historical odds unknown observation time: descriptive calibration only.",
          "Exhibition capture must be 10 to 20 minutes before cutoff; page weather must have verified timestamp or is excluded.",
          "No causal inference; small cells not printed in summary (annual minimum 100, recent minimum 30).",
          "No training or production modification. Gender composition is aggregate only."])
    Path("nirentan_combined_audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print("COMBINED_COVERAGE",json.dumps(out["coverage"]),flush=True)
    print("COMBINED_PREVIEW",json.dumps(preview_meta),flush=True)
    for k,v in sorted(out["annual"].items()):
        if k.startswith(("lane1_grade_ability_motor/","lane1_grade_market_gap/","lane1_relative_grade/")) and v["n"]>=MIN_N:print("COMBINED_ANNUAL",k,json.dumps(v),flush=True)
    for k,v in sorted(out["recent"].items()):
        if k.startswith("lane1_grade_") and v["n"]>=30:print("COMBINED_RECENT",k,json.dumps(v),flush=True)
if __name__=="__main__":main()
