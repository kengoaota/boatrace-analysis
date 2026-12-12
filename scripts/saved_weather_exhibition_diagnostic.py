"""Predeadline saved exhibition/weather coverage and retrospective error diagnostics."""
import argparse,collections,json,math,re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse,parse_qs
def read(p):return json.loads(p.read_text()) if p.is_file() else {}
def stamp(x):
    t=datetime.fromisoformat(x)
    if t.tzinfo is None:raise ValueError("timestamp")
    return t
def number(x):return type(x) in (int,float) and math.isfinite(x)
def pick(root,day,key,cut):
    v,r=map(int,key.split("-"));records=[]
    paths=list((root/"exhibition_live"/key).glob("*.json"))+list((root/"timed"/key).glob("*.json"))
    for p in paths:
        try:
            x=read(p);q=x["pages"]["beforeinfo"];at=stamp(q["fetched_at"])
            if q["status"]!="saved" or not at<cut or at.date().isoformat()!=day:continue
            if stamp(x["deadline"])!=cut:continue
            u=urlparse(q["source"]);z=parse_qs(u.query)
            if u.scheme!="https" or u.hostname!="www.boatrace.jp" or not u.path.endswith("/beforeinfo") or z.get("hd")!=[day.replace("-","")] or z.get("jcd")!=[f"{v:02}"] or z.get("rno")!=[str(r)]:continue
            preview=q["preview"];boats=preview["boats"];w=preview.get("weather") or {}
            if len(boats)!=6 or {a["boat"] for a in boats}!=set(range(1,7)):continue
            if not all(number(a.get("exhibition_time")) and 5<a["exhibition_time"]<9 for a in boats):continue
            records.append((at,preview))
        except (KeyError,TypeError,ValueError,IndexError):continue
    return max(records,key=lambda x:x[0]) if records else None
def bucket(w,edges):
    if not number(w):return "missing"
    for x in edges:
        if w<x:return "<"+str(x)
    return ">="+str(edges[-1])
def flags(preview):
    b=preview["boats"];w=preview.get("weather") or {}
    gap=max(x["exhibition_time"] for x in b)-min(x["exhibition_time"] for x in b)
    co=[x.get("exhibition_course") for x in b]
    f={"wind":bucket(w.get("wind_m_s"),(2,4,6)),"wave":bucket(w.get("wave_cm"),(2,5,10)),"air":bucket(w.get("air_c"),(10,20,30)),"water":bucket(w.get("water_c"),(10,20,30)),"exhibition_spread":bucket(gap,(.10,.20,.30)),"course_change":"yes" if sorted(b,key=lambda x:x["boat"]) and set(co)==set(range(1,7)) and any(x["boat"]!=x["exhibition_course"] for x in b) else "no" if set(co)==set(range(1,7)) else "unknown","parts_change":"yes" if any(str(x.get("parts_raw") or "").strip() for x in b) else "no","weather_timestamp_verified":str(preview.get("weather_timestamp_verified") is True)}
    return f
def main(a):
    coverage=collections.Counter();daily=collections.defaultdict(collections.Counter);venue=collections.defaultdict(collections.Counter);contexts={}
    for root in sorted((a.live/"live").glob("2026-12-*")):
        d=root.name
        if not "2026-12-01"<=d<="2026-12-12":continue
        for k,r in read(root/"schedule.json").get("races",{}).items():
            if r.get("status")=="cancelled":continue
            try:cut=stamp(d+"T"+r["deadline_jst"]+":00+09:00")
            except (KeyError,TypeError,ValueError):continue
            v=k.split("-")[0];coverage["scheduled"]+=1;daily[d]["scheduled"]+=1;venue[v]["scheduled"]+=1
            x=pick(root,d,k,cut)
            if not x:continue
            at,p=x;f=flags(p);contexts[d,k]=(at,f)
            for m in (coverage,daily[d],venue[v]):
                m["verified_predeadline_exhibition_fetch"]+=1
                m["all_four_weather_numeric"]+=int(all(f[z]!="missing" for z in ("wind","wave","air","water")))
                m["weather_source_timestamp_verified"]+=int(f["weather_timestamp_verified"]=="True")
    # Join only stored model predictions whose own timestamp is at or after the selected
    # preview observation; avoid using later preview data to explain an earlier forecast.
    groups=collections.defaultdict(lambda:collections.Counter());seen=set();excluded=collections.Counter()
    for droot in sorted(a.independent.glob("2026-12-*")):
        d=droot.name
        if not "2026-12-01"<=d<="2026-12-12":continue
        for row in read(droot/"score.json").get("races",[]):
            k=row["key"];model=row["model"];ident=(d,k,model)
            if ident in seen:continue
            seen.add(ident)
            if (d,k) not in contexts:excluded["no_preview"]+=1;continue
            at,f=contexts[d,k]
            eligible=False
            for p in (droot/"predictions"/k).glob("*/"+model+".json"):
                try:
                    q=read(p)
                    if q["status"]=="saved" and q["key"]==k and q["model"]==model and q["trifecta"]==row["trifecta"] and q["trio"]==row["trio"] and at<=stamp(q["calculated_at"])<stamp(q["cutoff"]):
                        eligible=True;break
                except (KeyError,TypeError,ValueError):continue
            if not eligible:excluded["no_matching_predeadline_prediction_after_preview"]+=1;continue
            for market in ("trifecta","trio"):
                name=model+"/"+market+"/"+row.get("history_status","unspecified")
                for axis,group in [("all","all")]+list(f.items()):
                    z=groups[name,axis,group];z["n"]+=1;z["hits"]+=int(row[market+"_hit"])
    report={"research_only":True,"range":["2026-12-01","2026-12-12"],"coverage":dict(coverage),"daily":dict(daily),"venue":dict(venue),"excluded_prediction_rows":dict(excluded),"diagnostics":{}}
    for (name,axis,group),z in sorted(groups.items()):
        report["diagnostics"].setdefault(name,{}).setdefault(axis,{})[group]={**dict(z),"hit_pct":100*z["hits"]/z["n"]}
    report["limitations"]=["Coverage uses saved beforeinfo fetch timestamps and verified source identity, not proof of weather publication timestamp. Most recent valid preview only; forecasts calculated earlier excluded rather than matched with later data.","Descriptive historical errors only; no new forecasts, wagering or rule optimization. Weather bands fixed before run; small subgroup counts not evidence of reliable effects. Missing and source timestamp status explicit."]
    assert coverage["scheduled"]>0
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"coverage":coverage,"excluded":excluded,"diagnostic_groups":len(groups)},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("live","independent","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
