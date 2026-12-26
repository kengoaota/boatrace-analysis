#!/usr/bin/env python3
"""As-of replay of day/venue axis and third2 accuracy gates; research only."""
import json,re,sys
from pathlib import Path
from datetime import datetime,timedelta
from collections import defaultdict,Counter
from independent_five_exacta_20261226 import read
def stamp(s):
 try:
  t=datetime.fromisoformat(s)
  return t if t.tzinfo else None
 except (ValueError,TypeError):return None
def result(path):
 raw=read(path)
 if raw.get("status")!="confirmed":return None
 result_at=stamp(raw.get("fetched_at")); combo=None;pay=None
 for tab in raw.get("tables") or []:
  for r in tab:
   if r and str(r[0]).strip()=="3連単" and len(r)>=3:
    x="".join(re.findall("[1-6]",str(r[1]))); y=re.sub("[^0-9]","",str(r[2]))
    if len(x)==3 and len(set(x))==3 and y:combo=x;pay=int(y);break
 if not (combo and result_at):return None
 return (combo,pay,result_at)
def pred(path,key,cut,kind):
 x=read(path)
 c=stamp(x.get("calculated_at"));co=stamp(x.get("cutoff"))
 if x.get("key")!=key or co!=cut or not c or c>cut-timedelta(minutes=2) or x.get("retrospective") is True:return None
 if kind=="axis":
  ex=(x.get("exclusion") or {}).get("excluded") or []
  fixed=(x.get("production_fixed_axis") or x.get("production_axis8") or {}).get("lanes") or []
  try:exc=[int(z["lane"]) for z in ex[:2]];fixed=[int(z) for z in fixed[:2]]
  except (TypeError,KeyError,ValueError):return None
  if len(set(exc))!=2 or len(set(fixed))!=2 or not all(1<=v<=6 for v in exc+fixed):return None
  return {"fixed":fixed,"excluded":exc,"calculated":c}
 tickets=x.get("tickets") or []
 if not isinstance(tickets,list):return None
 tickets=list(dict.fromkeys(str(t).replace("-","") for t in tickets))
 if not tickets or any(not re.fullmatch("[1-6]{3}",t) or len(set(t))!=3 for t in tickets):return None
 return {"tickets":tickets,"calculated":c}
def pct(vals):
 return sum(vals)/len(vals) if vals else None
def metrics(rows):
 stake=sum(x["stake"] for x in rows);pay=sum(x["pay"] for x in rows);n=len(rows)
 return {"races":n,"hits":sum(x["pay"]>0 for x in rows),"hit_pct":round(100*sum(x["pay"]>0 for x in rows)/n,2) if n else None,"stake":stake,"payout":pay,"profit":pay-stake,"roi_pct":round(100*pay/stake,2) if stake else None}
def main(live,ind):
 counts=Counter();rows=defaultdict(list); byvenue=defaultdict(lambda:defaultdict(list))
 for daydir in sorted(live.iterdir()):
  day=daydir.name
  if not daydir.is_dir() or not re.fullmatch(r"2026-12-\d\d",day) or not ("2026-12-01"<=day<="2026-12-25"):continue
  sched=read(daydir/"schedule.json").get("races",{}); events=[]
  for key,r in sched.items():
   try:cut=datetime.fromisoformat(day+"T"+r["deadline_jst"]+":00+09:00")
   except (KeyError,TypeError,ValueError):continue
   res=result(daydir/"results"/(key+".json"))
   if not res:continue
   counts["confirmed_with_3t_and_result_fetch_time"]+=1
   rev=cut.strftime("%H%M"); a=pred(ind/day/"axis_predictions"/key/rev/"axis.json",key,cut,"axis")
   t=pred(ind/day/"third2_predictions"/key/rev/"third2.json",key,cut,"third")
   if not a:counts["axis_unavailable_at_deadline_minus_2"]+=1
   if not t:counts["third2_unavailable_at_deadline_minus_2"]+=1
   events.append({"key":key,"cut":cut,"result":res,"axis":a,"third":t})
  for e in events:
   a=e["axis"];t=e["third"]
   if not a or not t:continue
   now=e["cut"]-timedelta(minutes=2);venue=e["key"][:2]
   prev=[p for p in events if p["key"][:2]==venue and p["cut"]<e["cut"] and p["result"][2]<=now]
   ax=[p for p in prev if p["axis"]]
   th=[p for p in prev if p["third"]]
   def am(p,mode):
    a=p["axis"];v=set(map(int,p["result"][0]))
    if mode=="fixed_joint":return all(x in v for x in a["fixed"])
    if mode=="excluded_joint":return all(x not in v for x in a["excluded"])
    if mode=="fixed_first":return a["fixed"][0] in v
    if mode=="excluded_first":return a["excluded"][0] not in v
   rates={m:pct([am(p,m) for p in ax]) for m in ("fixed_joint","excluded_joint","fixed_first","excluded_first")}
   third=pct([int(p["result"][0][2] in {x[2] for x in p["third"]["tickets"]}) for p in th])
   enough_ax=len(ax)>=3;enough_th=len(th)>=3
   choices={"all":True,"fixed_joint_60":enough_ax and rates["fixed_joint"]>=.6,"excluded_joint_60":enough_ax and rates["excluded_joint"]>=.6,
   "fixed_first_60":enough_ax and rates["fixed_first"]>=.6,"excluded_first_60":enough_ax and rates["excluded_first"]>=.6,
   "third_ticket_last_50":enough_th and third>=.5,
   "joint_both_60":enough_ax and rates["fixed_joint"]>=.6 and rates["excluded_joint"]>=.6,
   "joint_both_60_third_50":enough_ax and enough_th and rates["fixed_joint"]>=.6 and rates["excluded_joint"]>=.6 and third>=.5}
   n=len(t["tickets"]);c,pay,_=e["result"];x={"day":day,"venue":venue,"stake":100*n,"pay":pay if c in t["tickets"] else 0}
   counts["eligible_pair"]+=1
   counts["eligible_axis_history3"]+=int(enough_ax);counts["eligible_third_history3"]+=int(enough_th)
   for k,yes in choices.items():
    if yes:rows[k].append(x);byvenue[k][venue].append(x)
 report={"method":"third2 original tickets; criterion same venue prior results fetched by cutoff minus 2 minutes","dates":["2026-12-01","2026-12-25"],"counts":dict(counts),"rules":{k:{"all":metrics(v),"early":metrics([x for x in v if x["day"]<="2026-12-18"]),"late":metrics([x for x in v if x["day"]>"2026-12-18"])} for k,v in rows.items()},"by_venue":{k:{z:metrics(v) for z,v in vv.items()} for k,vv in byvenue.items()},"limitations":["third2 ticket final positions proxy; not independent third-place prediction","calculated_at alone cannot prove historical commit publication time","production_eligible false retained as research-only; no claim of historical availability","2 minute as-of rule assumption","minimum 3 settled forecasts per metric","result fetched_at is conservative proxy for publication time","historical forecasts may be retrospective despite timestamp","data missing and backfilled predictions not invented","payout final, not 2 minute fixed odds","no stake for races not chosen"],"production_change":False}
 print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
