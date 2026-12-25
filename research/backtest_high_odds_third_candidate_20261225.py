#!/usr/bin/env python3
import argparse,json,re,unicodedata,random
from pathlib import Path
def load(p,d=None):
 try:return json.loads(p.read_text(encoding="utf-8"))
 except:return d
def result(p):
 raw=load(p,{})
 if raw.get("status")!="confirmed":return None
 for tab in raw.get("tables") or []:
  market=""
  for row in tab or []:
   c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
   if not c:continue
   if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]):market=c.pop(0)
   elif not c[0]:c.pop(0)
   if market=="3連単" and len(c)>=2:
    combo="".join(re.findall("[1-6]",c[0])); pay=re.sub("[^0-9]","",c[1])
    if len(combo)==3 and len(set(combo))==3 and pay:return combo,int(pay)
 return None
def metric(xs,it,rng):
 if not xs:return None
 n=len(xs);stake=sum(x[1] for x in xs)
 def roi(s):return 100*sum(x[0] for x in s)/(100*stake)
 sims=sorted(roi([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(it))
 q=lambda p:sims[min(len(sims)-1,int(p*it))]
 return {"races":n,"hits":sum(x[2] for x in xs),"hit_rate_pct":round(100*sum(x[2] for x in xs)/n,3),"actual_roi_pct":round(roi(xs),3),"profit_yen":sum(x[0]-100*x[1] for x in xs),"mc_median_roi_pct":round(q(.5),3),"mc_p05_roi_pct":round(q(.05),3),"mc_p95_roi_pct":round(q(.95),3),"mc_prob_roi_ge_100_pct":round(100*sum(v>=100 for v in sims)/it,3)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--start",default="2026-12-01");ap.add_argument("--end",default="2026-12-25");ap.add_argument("--iterations",type=int,default=10000);a=ap.parse_args()
 rows={"current_all":[],"current_30plus":[],"previous_all":[],"previous_30plus":[],"current_plus_previous_30plus":[]}
 for day in a.root.iterdir():
  if not(a.start<=day.name<=a.end) or not day.is_dir():continue
  pred=load(day/"flexible_market_trifecta_latest.json",{}).get("races") or []
  for race in pred:
   key=race.get("key"); rr=result(day/"results"/f"{key}.json") if key else None
   if not rr:continue
   actual,payout=rr; methods=(race.get("methods") or {})
   cur=methods.get("current") or {}; prev=methods.get("previous") or {}
   c=str(cur.get("combination") or "").replace("-","");p=str(prev.get("combination") or "").replace("-","")
   try:co=float(cur.get("observed_odds"))
   except:co=None
   try:po=float(prev.get("observed_odds"))
   except:po=None
   if c and co:
    hit=int(c==actual);rows["current_all"].append((payout if hit else 0,1,hit))
    if co>=30:rows["current_30plus"].append((payout if hit else 0,1,hit))
   if p and po:
    hit=int(p==actual);rows["previous_all"].append((payout if hit else 0,1,hit))
    if po>=30:rows["previous_30plus"].append((payout if hit else 0,1,hit))
   candidates=[]
   if c and co>=30:candidates.append((c,co))
   if p and po>=30 and p not in {x[0] for x in candidates}:candidates.append((p,po))
   if candidates:
    hit=int(actual in {x[0] for x in candidates});rows["current_plus_previous_30plus"].append((payout if hit else 0,len(candidates),hit))
 rng=random.Random(20261225);report={"status":"research_only","rule":"direct 3連単 result evaluation; high-odds candidate >=30x","date_range":[a.start,a.end],"iterations":a.iterations,"results":{k:metric(v,a.iterations,rng) for k,v in rows.items()},"production_change":False}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
