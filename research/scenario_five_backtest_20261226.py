#!/usr/bin/env python3
"""Research-only scenario proxies; time-separated historical outcomes."""
import json,re,sys
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
from independent_five_exacta_20261226 import read,settled,forecast,summarize,PAIRS
def main(root):
 gc=Counter();vc=defaultdict(Counter);data=defaultdict(list);same=defaultdict(list);n=Counter();pervenue=defaultdict(lambda:defaultdict(list));days=set()
 for daydir in sorted(root.iterdir()):
  day=daydir.name
  if not daydir.is_dir() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",day) or day>"2026-12-25":continue
  sch=read(daydir/"schedule.json").get("races",{})
  results={p.stem:settled(p) for p in (daydir/"results").glob("*.json")}
  results={k:v for k,v in results.items() if v}
  for key,outcome in sorted(results.items()):
   if day<"2026-12-01":continue
   n["confirmed"]+=1;days.add(day)
   try:cut=datetime.fromisoformat(day+"T"+sch[key]["deadline_jst"]+":00+09:00")
   except (KeyError,ValueError,TypeError):n["no_schedule"]+=1;continue
   prev=vc[key[:2]]
   models=forecast(daydir,key,cut,gc,prev)
   # Explicit fixed scenario proxies: conditional ranking from prior-day outcomes, smoothed nationally.
   # No boat-specific career or winning-technique data is claimed.
   if sum(gc.values())>=100:
    prior={p:(gc[p]+1)/(sum(gc.values())+30) for p in PAIRS}
    score={p:prev[p]+60*prior[p] for p in PAIRS}
    # Top five of distinct 1st place class, not a prediction of winning technique.
    models["inner_head_proxy"]=sorted((p for p in PAIRS if p[0]==1),key=lambda p:(-score[p],p))[:5]
    models["outer_head_proxy"]=sorted((p for p in PAIRS if p[0] in (3,4,5,6)),key=lambda p:(-score[p],p))[:5]
   selected={k:models[k] for k in ("market15","exhibition","venue_history","inner_head_proxy","outer_head_proxy") if k in models}
   for k,ps in selected.items():
    x=(day,sum(outcome.get(p,0) for p in ps));data[k].append(x);pervenue[k][key[:2]].append(x)
   if len(selected)==5:
    for k,ps in selected.items():same[k].append((day,sum(outcome.get(p,0) for p in ps)))
  for key, outcomes in results.items():
   for p in outcomes:gc[p]+=1;vc[key[:2]][p]+=1
 report={"date_range":["2026-12-01","2026-12-25"],"source_scope":"saved pre-cutoff inputs and previous-day confirmed outcomes","days":len(days),"coverage":dict(n),"all_available":{k:summarize(v) for k,v in data.items()},"common":{k:{**summarize(v),"first":summarize([x for x in v if x[0]<="2026-12-18"]),"second":summarize([x for x in v if x[0]>"2026-12-18"])} for k,v in same.items()},"venue":{k:{z:summarize(v) for z,v in venues.items()} for k,venues in pervenue.items()},"limitations":["inner/outer head are prior-result proxies, not actual race technique or racer conditional model","the five methods are not statistically independent","historical reconstructed predictions","December has already been explored","3-place conditional odds simulation not performed"],"production_change":False}
 print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main(Path(sys.argv[1]))
