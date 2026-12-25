#!/usr/bin/env python3
"""Research-only Monte Carlo bootstrap for every exacta method."""
import argparse,json,re,unicodedata,random,math
from collections import defaultdict
from pathlib import Path

def load(p,d=None):
    try:return json.loads(p.read_text(encoding="utf-8"))
    except (OSError,ValueError,TypeError):return d

def result(p):
    raw=load(p,{})
    if raw.get("status")!="confirmed": return None
    wins={}
    for table in raw.get("tables") or []:
        market=""
        for row in table or []:
            c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
            if not c: continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]): market=c.pop(0)
            elif not c[0]: c.pop(0)
            if market=="2連単" and len(c)>=2:
                combo="".join(re.findall(r"[1-6]",c[0]))
                payout=re.sub(r"[^0-9]","",c[1])
                if len(combo)==2 and len(set(combo))==2 and payout:
                    wins[combo]=int(payout)
    return max(wins.items(),key=lambda x:x[1]) if wins else None

def top_pick(race,method):
    ms=race.get("methods") if isinstance(race,dict) else {}
    item=ms.get(method) if isinstance(ms,dict) else None
    ranked=item.get("ranked") if isinstance(item,dict) else None
    if not isinstance(ranked,list): return None
    for row in ranked:
        if not isinstance(row,dict): continue
        combo=str(row.get("combination") or "").replace("-","").replace(" ","")
        if len(combo)==2 and len(set(combo))==2:
            return combo
    return None

def summarize(xs,iterations,rng):
    n=len(xs)
    if not n:return {"races":0}
    def roi(sample):
        return sum(x[0] for x in sample)/n
    actual=roi(xs)
    sims=[]
    for _ in range(iterations):
        sample=[xs[rng.randrange(n)] for _ in range(n)]
        sims.append(roi(sample))
    sims.sort()
    q=lambda p:sims[min(len(sims)-1,int(p*len(sims)))]
    return {"races":n,"hits":sum(x[1]>0 for x in xs),
            "hit_rate_pct":round(100*sum(x[1]>0 for x in xs)/n,3),
            "actual_roi_pct":round(actual,3),
            "actual_profit_yen":round(sum(x[0] for x in xs)-100*n,2),
            "mc_mean_roi_pct":round(sum(sims)/len(sims),3),
            "mc_median_roi_pct":round(q(.5),3),
            "mc_p05_roi_pct":round(q(.05),3),
            "mc_p95_roi_pct":round(q(.95),3),
            "mc_prob_roi_ge_100_pct":round(100*sum(v>=100 for v in sims)/len(sims),3),
            "mc_prob_profit_pct":round(100*sum(v>100 for v in sims)/len(sims),3)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--start",default="2026-12-01");ap.add_argument("--end",default="2026-12-25");ap.add_argument("--iterations",type=int,default=10000);a=ap.parse_args()
    rows=defaultdict(list);missing=0
    for day in sorted(a.root.iterdir()):
        date=day.name
        if not (a.start<=date<=a.end) or not day.is_dir():continue
        obj=load(day/"exacta_latest.json",{}); races=obj.get("races") if isinstance(obj,dict) else []
        if not isinstance(races,list):continue
        for race in races:
            key=race.get("key") if isinstance(race,dict) else None
            r=result(day/"results"/f"{key}.json") if key else None
            if not r: missing+=1; continue
            actual,payout=r
            methods=race.get("methods") if isinstance(race,dict) else {}
            if not isinstance(methods,dict):continue
            for method in methods:
                combo=top_pick(race,method)
                if combo:
                    rows[method].append((100+payout-100 if combo==actual else 0, 1 if combo==actual else 0))
                    # payout value is net stake-neutral payout; losing purchase returns zero
                    if combo==actual: rows[method][-1]=(payout,1)
                    else: rows[method][-1]=(0,0)
    rng=random.Random(20261225)
    report={"status":"research_only","rule":"one top-ranked 2連単 purchase per method; bootstrap Monte Carlo","date_range":[a.start,a.end],"iterations":a.iterations,"methods":{m:summarize(v,a.iterations,rng) for m,v in sorted(rows.items())},"missing_results":missing,"production_change":False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

# rerun

# rerun2
