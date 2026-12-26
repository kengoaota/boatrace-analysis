#!/usr/bin/env python3
import argparse,json,re,unicodedata,random
from collections import defaultdict
from pathlib import Path
def load(p,d=None):
 try:return json.loads(p.read_text(encoding="utf-8"))
 except:return d
def actual_result(p):
 raw=load(p,{})
 if raw.get("status")!="confirmed":return None
 wins={}
 for tab in raw.get("tables") or []:
  market=""
  for row in tab or []:
   c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
   if not c:continue
   if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]):market=c.pop(0)
   elif not c[0]:c.pop(0)
   if market=="2連単" and len(c)>=2:
    combo="".join(re.findall("[1-6]",c[0]));pay=re.sub("[^0-9]","",c[1])
    if len(combo)==2 and len(set(combo))==2 and pay:wins[combo]=int(pay)
 return max(wins.items(),key=lambda z:z[1]) if wins else None
def odds30(race,method):
 item=(race.get("methods") or {}).get(method,{}) if isinstance(race,dict) else {}
 src=item.get("research_ranked_all") or item.get("ranked") or []
 out=[]
 for row in src:
  if not isinstance(row,dict):continue
  c=str(row.get("combination") or "").replace("-","").replace(" ","")
  try:o=float(row.get("odds"))
  except:continue
  if len(c)==2 and len(set(c))==2 and o>0 and c not in {x[0] for x in out}:out.append((c,o))
 return out[:30]
def mc(rows,it,rng):
 if not rows:return {"races":0}
 n=len(rows); stake=sum(x[1] for x in rows); ret=sum(x[0] for x in rows)
 def roi(s):return 100*sum(x[0] for x in s)/sum(x[1] for x in s)
 sims=sorted(roi([rows[rng.randrange(n)] for _ in range(n)]) for _ in range(it))
 q=lambda p:sims[min(len(sims)-1,int(p*it))]
 return {"races":n,"avg_stake_yen":round(stake/n,2),"return_yen":round(ret,2),"profit_yen":round(ret-stake,2),"actual_roi_pct":round(roi(rows),3),"mc_median_roi_pct":round(q(.5),3),"mc_p05_roi_pct":round(q(.05),3),"mc_p95_roi_pct":round(q(.95),3),"mc_prob_roi_ge_100_pct":round(100*sum(v>=100 for v in sims)/it,3)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--start",default="2026-12-01");ap.add_argument("--end",default="2026-12-25");ap.add_argument("--iterations",type=int,default=10000);a=ap.parse_args()
 rows=defaultdict(list); coverage=defaultdict(int); eligible=defaultdict(int); missing=0
 for day in a.root.iterdir():
  if not(a.start<=day.name<=a.end) or not day.is_dir():continue
  obj=load(day/"exacta_latest.json",{}); races=obj.get("races") if isinstance(obj,dict) else []
  for race in races or []:
   key=race.get("key"); rr=actual_result(day/"results"/f"{key}.json") if key else None
   if not rr:missing+=1;continue
   actual,payout=rr
   for method in (race.get("methods") or {}):
    if not method.endswith("_15m"):continue
    ps=odds30(race,method)
    if len(ps)<20:continue
    coverage[method]+=1; inv=sum(1/o for _,o in ps)
    hitp=next((o for c,o in ps if c==actual),None)
    if hitp is None:continue
    # flat 100 all available combinations
    rows[(method,"flat100")].append((payout,100*len(ps)))
    # inverse-odds allocation; fixed total 3000 yen, continuous allocation
    weights=[(1/o)/inv for _,o in ps]; stakes=[3000*w for w in weights]
    stake=3000; actual_stake=stakes[[c for c,_ in ps].index(actual)]
    rows[(method,"inverse_budget3000")].append((hitp*actual_stake,stake))
    # guaranteed +10% using 15m odds: only if theoretical portfolio return >=110%
    if inv<=1/1.10:
     eligible[(method,"target110")]+=1
     rows[(method,"target110")].append((hitp*actual_stake,stake))
    # simple odds tiers
    tier_stake=lambda o:100 if o<10 else 200 if o<30 else 300
    ts=[tier_stake(o) for _,o in ps]; total=sum(ts); ast=ts[[c for c,_ in ps].index(actual)]
    rows[(method,"tier_100_200_300")].append((payout if ast else 0,total))
 report={"status":"research_only","rule":"all 2連単 combinations from 15m predicted odds; variable stake tests","date_range":[a.start,a.end],"iterations":a.iterations,"coverage":dict(coverage),"target110_eligible":{f"{m}:{s}":n for (m,s),n in eligible.items()},"results":{},"missing_results":missing,"production_change":False}
 rng=random.Random(20261226)
 for (m,s),xs in sorted(rows.items()):report["results"].setdefault(m,{})[s]=mc(xs,a.iterations,rng)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

# corrected all30 stake
