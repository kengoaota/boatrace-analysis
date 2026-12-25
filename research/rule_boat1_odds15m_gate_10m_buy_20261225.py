#!/usr/bin/env python3
"""Research-only: 15m odds gate, 10m current-method purchase."""
import argparse,json,re,unicodedata
from collections import defaultdict
from pathlib import Path

DATES=[f"2026-12-{d:02d}" for d in range(1,26)]
THRESHOLDS=[round(3.0+i*.25,2) for i in range(9)]
PAIRS=(("exacta_market_15m","exacta_market"),("trifecta_market_marginal_15m","trifecta_market_marginal"))

def load(p,d=None):
    try:return json.loads(p.read_text(encoding="utf-8"))
    except (OSError,ValueError,TypeError):return d

def result(path):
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
                n=re.findall("[1-6]",c[0]); paid=re.sub("[^0-9]","",c[1])
                if len(n)==len(set(n))==2 and paid:wins["".join(n)]=int(paid)
    return wins or None

def pick(race,method):
    ms=race.get("methods") if isinstance(race,dict) else {}
    item=ms.get(method) if isinstance(ms,dict) else None
    ranked=item.get("ranked") if isinstance(item,dict) else None
    if not isinstance(ranked,list):return None
    for row in ranked:
        if not isinstance(row,dict):continue
        combo=str(row.get("combination") or "").replace("-","").replace(" ","")
        try:odds=float(row.get("odds"))
        except (TypeError,ValueError):continue
        if len(combo)==2 and combo[0]=="1" and combo[1]!="1" and odds>0:return combo,odds
    return None

def metric(rows,t):
    xs=[r for r in rows if r["gate_odds"]>=t]
    hit=sum(r["actual"]==r["buy_combo"] for r in xs)
    payout=sum(r["payout"] for r in xs); stake=100*len(xs)
    pays=sorted((r["payout"] for r in xs if r["payout"]>0),reverse=True)
    days=defaultdict(list);venues=defaultdict(list)
    for r in xs:days[r["date"]].append(r);venues[r["venue"]].append(r)
    def m(g):
        h=sum(x["actual"]==x["buy_combo"] for x in g);p=sum(x["payout"] for x in g);s=100*len(g)
        return {"races":len(g),"hits":h,"hit_rate_pct":round(100*h/len(g),3) if g else None,"stake_yen":s,"payout_yen":p,"profit_yen":p-s,"roi_pct":round(100*p/s,3) if s else None}
    return {**m(xs),"gate_rows":len(rows),"gate_rate_pct":round(100*len(xs)/len(rows),3) if rows else None,
            "roi_without_top1_pct":round(100*(payout-sum(pays[:1]))/stake,3) if stake else None,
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
            wins=result(day/"results"/f"{key}.json")
            if not wins:missing["unsettled_or_unparseable"]+=1;continue
            actual,payout=max(wins.items(),key=lambda x:x[1])
            for gate,buy in PAIRS:
                gp=pick(race,gate);bp=pick(race,buy)
                if gp and bp:
                    rows[f"{gate}_gate__{buy}_buy"].append({"date":date,"venue":str(key).split("-")[0],"key":key,
                        "gate_odds":gp[1],"buy_combo":bp[0],"buy_odds":bp[1],"actual":actual,"payout":payout if actual==bp[0] else 0})
    report={"status":"research_only","rule":"15m 1-head odds is a gate; 10m current method supplies the purchased exacta",
            "thresholds":THRESHOLDS,"date_range":[a.start,a.end],
            "methods":{k:{str(t):metric(v,t) for t in THRESHOLDS} for k,v in sorted(rows.items())},
            "source_rows":{k:len(v) for k,v in sorted(rows.items())},"missing":dict(missing),"production_change":False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({m:{t:{k:d[k] for k in ("races","gate_rate_pct","hits","hit_rate_pct","roi_pct","profit_yen","roi_without_top3_pct","positive_days","positive_venues")} for t,d in v.items()} for m,v in report["methods"].items()},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
\n# research-only; no production change\n