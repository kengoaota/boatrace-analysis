#!/usr/bin/env python3
"""15-minute odds threshold backtest for the current 1-head purchase rule."""
import argparse, json, re, unicodedata
from collections import defaultdict
from pathlib import Path

DATES=[f"2026-12-{d:02d}" for d in range(1,26)]
THRESHOLDS=[round(2.0+i*.25,2) for i in range(17)]
METHODS=("exacta_market_15m","trifecta_market_marginal_15m")


def load(path, default=None):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError,TypeError): return default


def settle(path, combo):
    raw=load(path,{})
    if not isinstance(raw,dict) or raw.get("status")!="confirmed": return None
    wins={}
    for table in raw.get("tables") or []:
        market=""
        for row in table or []:
            cells=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
            if not cells: continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",cells[0]):
                market=cells.pop(0)
            elif not cells[0]: cells.pop(0)
            if market=="2連単" and len(cells)>=2:
                nums=re.findall("[1-6]",cells[0])
                paid=re.sub("[^0-9]","",cells[1])
                if len(nums)==len(set(nums))==2 and paid: wins["".join(nums)]=int(paid)
    return wins.get(combo) if wins else None


def leading_one_head(race,method):
    methods=race.get("methods") if isinstance(race,dict) else {}
    item=methods.get(method) if isinstance(methods,dict) else None
    ranked=item.get("ranked") if isinstance(item,dict) else None
    if not isinstance(ranked,list): return None
    for row in ranked:
        if not isinstance(row,dict): continue
        combo=str(row.get("combination") or "").replace("-","").replace(" ","")
        try: odds=float(row.get("odds"))
        except (TypeError,ValueError): continue
        if len(combo)==2 and combo[0]=="1" and combo[1]!="1" and odds>0:
            return combo,odds
    return None


def metrics(rows,threshold):
    chosen=[r for r in rows if r["odds"]>=threshold]
    hits=sum(r["actual"]==r["combo"] for r in chosen)
    payout=sum(r["payout"] for r in chosen)
    stake=100*len(chosen)
    pays=sorted((r["payout"] for r in chosen if r["payout"]>0),reverse=True)
    def group_metrics(group):
        h=sum(x["actual"]==x["combo"] for x in group)
        p=sum(x["payout"] for x in group)
        s=100*len(group)
        return {"races":len(group),"hits":h,
                "hit_rate_pct":round(100*h/len(group),3) if group else None,
                "stake_yen":s,"payout_yen":p,"profit_yen":p-s,
                "roi_pct":round(100*p/s,3) if s else None}
    by_day=defaultdict(list); by_venue=defaultdict(list)
    for r in chosen:
        by_day[r["date"]].append(r); by_venue[r["venue"]].append(r)
    return {
        **group_metrics(chosen),
        "candidate_rows":len(rows),
        "purchase_rate_pct":round(100*len(chosen)/len(rows),3) if rows else None,
        "roi_without_top1_pct":round(100*(payout-sum(pays[:1]))/stake,3) if stake else None,
        "roi_without_top3_pct":round(100*(payout-sum(pays[:3]))/stake,3) if stake else None,
        "positive_days":sum(v["profit_yen"]>0 for v in map(group_metrics,by_day.values())),
        "days":len(by_day),
        "positive_venues":sum(v["profit_yen"]>0 for v in map(group_metrics,by_venue.values())),
        "venues":len(by_venue),
        "by_day":{k:group_metrics(v) for k,v in sorted(by_day.items())},
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--start",default="2026-12-01")
    ap.add_argument("--end",default="2026-12-25")
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    rows=defaultdict(list); missing=defaultdict(int)
    for date in DATES:
        if not a.start<=date<=a.end: continue
        day=a.root/date
        obj=load(day/"exacta_latest.json",{})
        races=obj.get("races") if isinstance(obj,dict) else None
        if not isinstance(races,list): missing["exacta_latest"]+=1; continue
        for race in races:
            key=race.get("key") if isinstance(race,dict) else None
            if not key: continue
            actual=None; paid=0
            for x in "123456":
                for y in "123456":
                    if x==y: continue
                    v=settle(day/"results"/f"{key}.json",x+y)
                    if v:
                        actual=x+y; paid=v; break
                if actual: break
            if not actual:
                missing["unsettled_or_unparseable"]+=1; continue
            for method in METHODS:
                pick=leading_one_head(race,method)
                if pick:
                    combo,odds=pick
                    rows[method].append({"date":date,"venue":str(key).split("-")[0],
                        "key":key,"combo":combo,"odds":odds,"actual":actual,
                        "payout":paid if actual==combo else 0})
    report={"status":"research_only","rule":"use 15-minute odds; buy saved leading 1-head exacta if odds >= threshold",
            "thresholds":THRESHOLDS,"date_range":[a.start,a.end],
            "methods":{m:{str(t):metrics(v,t) for t in THRESHOLDS} for m,v in sorted(rows.items())},
            "source_rows":{m:len(v) for m,v in sorted(rows.items())},
            "missing":dict(missing),"production_change":False}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    compact={}
    for m,vals in report["methods"].items():
        compact[m]={t:{k:d[k] for k in ("races","purchase_rate_pct","hit_rate_pct","roi_pct","profit_yen","roi_without_top3_pct","positive_days","positive_venues")} for t,d in vals.items()}
    print(json.dumps(compact,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
