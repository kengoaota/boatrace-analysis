#!/usr/bin/env python3
import argparse,json,re,unicodedata,random
from collections import defaultdict
from pathlib import Path
TH=[3.5,4.0,4.5,4.75,5.0]; NS=[1,3,5]
def load(p,d=None):
 try:return json.loads(p.read_text(encoding="utf-8"))
 except: return d
def result(p):
 raw=load(p,{})
 if raw.get("status")!="confirmed":return None
 w={}
 for tab in raw.get("tables") or []:
  market=""
  for row in tab or []:
   c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
   if not c:continue
   if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]):market=c.pop(0)
   elif not c[0]:c.pop(0)
   if market=="2連単" and len(c)>=2:
    combo="".join(re.findall("[1-6]",c[0])); pay=re.sub("[^0-9]","",c[1])
    if len(combo)==2 and len(set(combo))==2 and pay:w[combo]=int(pay)
 return max(w.items(),key=lambda x:x[1]) if w else None
def picks(race,method):
 item=(race.get("methods") or {}).get(method,{}) if isinstance(race,dict) else {}
 out=[]
 for row in item.get("ranked") or []:
  if not isinstance(row,dict):continue
  c=str(row.get("combination") or "").replace("-","").replace(" ","")
  try:o=float(row.get("odds"))
  except:continue
  if len(c)==2 and len(set(c))==2 and o>0:out.append((c,o))
 return out
def metric(xs,it,rng):
 if not xs:return {"races":0}
 n=len(xs); actual=100*sum(x[0] for x in xs)/(100*sum(x[1] for x in xs))
 sims=[]
 for _ in range(it):
  sims.append(100*sum(xs[rng.randrange(n)][0] for _ in range(n))/(100*sum(x[1] for x in xs)))
 sims.sort(); q=lambda p:sims[min(len(sims)-1,int(p*len(sims)))]
 return {"races":n,"actual_roi_pct":round(actual,3),"actual_profit_yen":round(sum(x[0]-100*x[1] for x in xs),2),
 "mc_mean_roi_pct":round(sum(sims)/it,3),"mc_median_roi_pct":round(q(.5),3),
 "mc_p05_roi_pct":round(q(.05),3),"mc_p95_roi_pct":round(q(.95),3),
 "mc_prob_roi_ge_100_pct":round(100*sum(v>=100 for v in sims)/it,3),
 "mc_prob_profit_pct":round(100*sum(v>100 for v in sims)/it,3)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--start",default="2026-12-01");ap.add_argument("--end",default="2026-12-25");ap.add_argument("--iterations",type=int,default=10000);a=ap.parse_args()
 data=defaultdict(list)
 for day in a.root.iterdir():
  if not(a.start<=day.name<=a.end) or not day.is_dir():continue
  races=(load(day/"exacta_latest.json",{}) or {}).get("races") or []
  for race in races:
   key=race.get("key"); rr=result(day/"results"/f"{key}.json") if key else None
   if not rr:continue
   actual,payout=rr
   for method in (race.get("methods") or {}):
    ps=picks(race,method)
    for t in TH:
     if not ps or ps[0][1]<t:continue
     for n in NS:
      chosen=ps[:n]; stake=len(chosen); ret=payout if actual in {c for c,o in chosen} else 0
      data[(method,t,n)].append((ret,stake))
 rng=random.Random(20261225)
 report={"status":"research_only","rule":"top N ranked exacta picks when first pick odds >= threshold; bootstrap MC","date_range":[a.start,a.end],"iterations":a.iterations,"results":{},"production_change":False}
 for (m,t,n),xs in sorted(data.items()):
  report["results"].setdefault(m,{})[f"{t:.2f}x_{n}points"]=metric(xs,a.iterations,rng)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 for m,vals in report["results"].items():
  best=max(vals.items(),key=lambda z:z[1].get("actual_roi_pct",-1))
  print(m,best)
if __name__=="__main__":main()

# rerun corrected
