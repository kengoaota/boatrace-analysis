#!/usr/bin/env python3
import argparse,json,re,unicodedata,random
from pathlib import Path
def load(p,d=None):
 try:return json.loads(p.read_text(encoding="utf-8"))
 except:return d
def result(p):
 r=load(p,{})
 if r.get("status")!="confirmed":return None
 w={}
 for tab in r.get("tables") or []:
  m=""
  for row in tab or []:
   c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
   if not c:continue
   if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]):m=c.pop(0)
   elif not c[0]:c.pop(0)
   if m=="2連単" and len(c)>=2:
    q="".join(re.findall("[1-6]",c[0]));payout=re.sub("[^0-9]","",c[1])
    if len(q)==2 and len(set(q))==2 and payout:w[q]=int(payout)
 return max(w.items(),key=lambda x:x[1]) if w else None
def picks(race,m):
 out=[]
 for x in ((race.get("methods") or {}).get(m,{}) or {}).get("ranked") or []:
  if not isinstance(x,dict):continue
  c=str(x.get("combination") or "").replace("-","").replace(" ","")
  try:o=float(x.get("odds"))
  except:continue
  if len(c)==2 and len(set(c))==2 and o>0:out.append((c,o))
 return out
def mc(xs,it,rng):
 if not xs:return None
 n=len(xs); stake=sum(x[1] for x in xs)
 def roi(sample):return 100*sum(x[0] for x in sample)/(100*stake)
 sims=sorted(roi([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(it))
 q=lambda p:sims[min(len(sims)-1,int(p*it))]
 return {"races":n,"actual_roi_pct":round(roi(xs),3),"profit_yen":sum(x[0]-100*x[1] for x in xs),"mc_median_roi_pct":round(q(.5),3),"mc_p05_roi_pct":round(q(.05),3),"mc_p95_roi_pct":round(q(.95),3),"mc_prob_roi_ge_100_pct":round(100*sum(v>=100 for v in sims)/it,3)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--start",default="2026-12-01");ap.add_argument("--end",default="2026-12-25");ap.add_argument("--iterations",type=int,default=10000);a=ap.parse_args()
 data={}
 for day in a.root.iterdir():
  if not(a.start<=day.name<=a.end) or not day.is_dir():continue
  for race in (load(day/"exacta_latest.json",{}) or {}).get("races") or []:
   key=race.get("key");rr=result(day/"results"/f"{key}.json") if key else None
   if not rr:continue
   actual,payout=rr
   for m in (race.get("methods") or {}):
    ps=picks(race,m)
    if not ps:continue
    o=ps[0][1]
    for name,n,gate in [("fixed1",1,0),("band_1_3_5",1 if o<11 else 3 if o<30 else 5,0),("band_gate3.5",1 if o<11 else 3 if o<30 else 5,3.5)]:
     if o<gate:continue
     chosen=ps[:n];data.setdefault((m,name),[]).append((payout if actual in {c for c,_ in chosen} else 0,n))
 rng=random.Random(20261225);report={"status":"research_only","rule":"variable purchase points by predicted odds band: <11=1, 11-30=3, >=30=5","date_range":[a.start,a.end],"iterations":a.iterations,"results":{},"production_change":False}
 for (m,s),xs in sorted(data.items()):report["results"].setdefault(m,{})[s]=mc(xs,a.iterations,rng)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 for m,v in report["results"].items():print(m,json.dumps(v,ensure_ascii=False))
if __name__=="__main__":main()

# corrected rerun
