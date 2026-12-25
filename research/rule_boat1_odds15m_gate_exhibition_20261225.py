#!/usr/bin/env python3
"""Research-only: 15m 1-head odds gate + exhibition rank + 10m purchase."""
import argparse,json,re,unicodedata
from collections import defaultdict
from pathlib import Path

DATES=[f"2026-12-{d:02d}" for d in range(1,26)]
THRESHOLDS=[4.0,4.25,4.5,4.75,5.0]
PAIRS=(("exacta_market_15m","exacta_market"),("trifecta_market_marginal_15m","trifecta_market_marginal"))

def load(p,d=None):
    try:return json.loads(p.read_text(encoding="utf-8"))
    except (OSError,ValueError,TypeError):return d

def exacta_result(path):
    raw=load(path,{})
    if not isinstance(raw,dict) or raw.get("status")!="confirmed":return None
    wins={}
    for table in raw.get("tables") or []:
        market=""
        for row in table or []:
            c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
            if not c:continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]):market=c.pop(0)
            elif not c[0]:c.pop(0)
            if market=="2連単" and len(c)>=2:
                n=re.findall("[1-6]",c[0]);p=re.sub("[^0-9]","",c[1])
                if len(n)==len(set(n))==2 and p:wins["".join(n)]=int(p)
    return max(wins.items(),key=lambda x:x[1]) if wins else None

def pick(race,method):
    ms=race.get("methods") if isinstance(race,dict) else {}
    item=ms.get(method) if isinstance(ms,dict) else None
    ranked=item.get("ranked") if isinstance(item,dict) else None
    if not isinstance(ranked,list):return None
    for row in ranked:
        if not isinstance(row,dict):continue
        combo=str(row.get("combination") or "").replace("-","").replace(" ","")
        try:o=float(row.get("odds"))
        except (TypeError,ValueError):continue
        if len(combo)==2 and combo[0]=="1" and combo[1]!="1" and o>0:return combo,o
    return None

def exhibition_rank(day,key):
    folder=day/"exhibition_live"/key
    best=None
    if not folder.is_dir():return None
    for path in folder.glob("*.json"):
        obj=load(path,{})
        try:
            preview=obj["pages"]["beforeinfo"]["preview"]["boats"]
            fetched=obj["pages"]["beforeinfo"].get("fetched_at","")
            times={int(x["boat"]):float(x["exhibition_time"]) for x in preview}
            if set(times)!=set(range(1,7)):continue
            rank=1+sum(times[b]<times[1] for b in range(2,7))
            candidate=(fetched,rank,times[1],min(times.values()))
            if best is None or candidate[0]>best[0]:best=candidate
        except (KeyError,TypeError,ValueError):continue
    return None if best is None else {"rank":best[1],"boat1_time":best[2],"best_time":best[3]}

def metric(rows,threshold,max_rank=None):
    xs=[r for r in rows if r["gate_odds"]>=threshold and (max_rank is None or (r["ex_rank"] is not None and r["ex_rank"]<=max_rank))]
    hits=sum(r["actual"]==r["buy_combo"] for r in xs); payout=sum(r["payout"] for r in xs); stake=100*len(xs)
    pays=sorted((r["payout"] for r in xs if r["payout"]>0),reverse=True)
    days=defaultdict(list);venues=defaultdict(list)
    for r in xs:days[r["date"]].append(r);venues[r["venue"]].append(r)
    def m(g):
        h=sum(x["actual"]==x["buy_combo"] for x in g);p=sum(x["payout"] for x in g);s=100*len(g)
        return {"races":len(g),"hits":h,"hit_rate_pct":round(100*h/len(g),3) if g else None,"stake_yen":s,"payout_yen":p,"profit_yen":p-s,"roi_pct":round(100*p/s,3) if s else None}
    return {**m(xs),"candidate_rows":len(rows),"exhibition_coverage_pct":round(100*sum(r["ex_rank"] is not None for r in rows)/len(rows),3) if rows else None,
            "purchase_rate_pct":round(100*len(xs)/len(rows),3) if rows else None,
            "roi_without_top3_pct":round(100*(payout-sum(pays[:3]))/stake,3) if stake else None,
            "positive_days":sum(m(v)["profit_yen"]>0 for v in days.values()),"days":len(days),
            "positive_venues":sum(m(v)["profit_yen"]>0 for v in venues.values()),"venues":len(venues)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--start",default="2026-12-01");ap.add_argument("--end",default="2026-12-25");a=ap.parse_args()
    rows=defaultdict(list);missing=defaultdict(int)
    for date in DATES:
        if not a.start<=date<=a.end:continue
        day=a.root/date;obj=load(day/"exacta_latest.json",{});races=obj.get("races") if isinstance(obj,dict) else None
        if not isinstance(races,list):missing["exacta_latest"]+=1;continue
        for race in races:
            key=race.get("key") if isinstance(race,dict) else None
            if not key:continue
            settled=exacta_result(day/"results"/f"{key}.json")
            if not settled:missing["unsettled_or_unparseable"]+=1;continue
            actual,payout=settled;ex=exhibition_rank(day,key)
            for gate,buy in PAIRS:
                gp=pick(race,gate);bp=pick(race,buy)
                if gp and bp:rows[f"{gate}__{buy}"].append({"date":date,"venue":key.split("-")[0],"key":key,"gate_odds":gp[1],"buy_combo":bp[0],"actual":actual,"payout":payout if actual==bp[0] else 0,"ex_rank":None if ex is None else ex["rank"]})
    report={"status":"research_only","rule":"15m odds gate + exhibition rank filter + 10m purchase","thresholds":THRESHOLDS,"date_range":[a.start,a.end],
            "methods":{m:{"no_exhibition_filter":{str(t):metric(v,t,None) for t in THRESHOLDS},"exhibition_rank_2_or_better":{str(t):metric(v,t,2) for t in THRESHOLDS},"exhibition_rank_3_or_better":{str(t):metric(v,t,3) for t in THRESHOLDS}} for m,v in sorted(rows.items())},
            "source_rows":{m:len(v) for m,v in sorted(rows.items())},"missing":dict(missing),"production_change":False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({m:{f"{kind}:{t}":{k:d[k] for k in ("races","purchase_rate_pct","hit_rate_pct","roi_pct","profit_yen","roi_without_top3_pct","positive_days","positive_venues","exhibition_coverage_pct")} for kind,vals in v.items() for t,d in vals.items()} for m,v in report["methods"].items()},ensure_ascii=False,indent=2))
if __name__=="__main__":main()

# trigger
