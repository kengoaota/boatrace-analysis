#!/usr/bin/env python3
"""Sweep 1-10 fixed points for conditional model and per-venue chronological replay."""
import json,subprocess,sys
from pathlib import Path
source=Path(__file__).with_name("racer_technique_conditional_20261226.py").read_text()
out={}
for n in range(1,11):
    s=source.replace('return sorted(s,key=lambda p:(-s[p],p))[:5]',f'return sorted(s,key=lambda p:(-s[p],p))[:{n}]')
    marker='def result_info(path):'
    replacement=f'''def summarize(rows):
    if not rows:return {{"races":0}}
    n=len(rows);hits=sum(x[1]>0 for x in rows);paid=sum(x[1] for x in rows);stake={n}*100*n
    tops=sum(sorted((x[1] for x in rows),reverse=True)[:3])
    return {{"races":n,"hits":hits,"hit_pct":round(100*hits/n,2),"roi_pct":round(100*paid/stake,2),"profit":paid-stake,"roi_without_top3_pct":round(100*(paid-tops)/stake,2)}}
'''
    s=s.replace(marker,replacement+marker).replace('vv:summarize(v) for vv,v in by.items()','vv:summ(v) for vv,v in by.items()')
    # Only conditional variant uses top(s); baselines still five points and must be ignored.
    p=subprocess.run([sys.executable,"-c",s,sys.argv[1]],capture_output=True,text=True,check=True)
    result=json.loads(p.stdout)
    out[str(n)]={"conditional":result["all_available"]["conditional"],"venues":result["venues"]["conditional"],"coverage":result["coverage"]}
    print(json.dumps({"points":n,"conditional":out[str(n)]["conditional"]},ensure_ascii=False),flush=True)
# Fixed selection based on first 18 days; evaluate selected points on later days.
venues=sorted(set().union(*(set(v["venues"]) for v in out.values())))
chosen={}
for venue in venues:
    options=[(out[str(n)]["venues"][venue]["early"].get("roi_pct",-1),n) for n in range(1,11) if venue in out[str(n)]["venues"] and out[str(n)]["venues"][venue]["early"].get("races",0)>=30]
    if not options:continue
    _,n=max(options,key=lambda x:(x[0],-x[1]))
    chosen[venue]={"points":n,"train":out[str(n)]["venues"][venue]["early"],"test":out[str(n)]["venues"][venue]["late"]}
print("VENUE_SELECTED "+json.dumps(chosen,ensure_ascii=False),flush=True)
print("ALL_RESULTS "+json.dumps(out,ensure_ascii=False),flush=True)
