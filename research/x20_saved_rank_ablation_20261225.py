#!/usr/bin/env python3
"""Audit saved x20 exacta top-five selections without changing production.

Only uses race-wise, pre-cutoff archived x20 picks. Choose a rank subset
on Dec 14–21, then test once on Dec 22–24. Actual payouts come from the
recorded x20 top5 settlement, not estimated/pre-race odds. This is a rank
ablation, NOT prospective proof of a new model or calibrated EV.
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

TRAIN_END = "2026-12-21"
TEST_START = "2026-12-22"
TEST_END = "2026-12-24"
METHOD = "exacta_x20_top5"

def get_rows(root, start, end):
    rows, missing_days = [], []
    for date in [f"2026-12-{d:02d}" for d in range(14, 26)]:
        if not start <= date <= end: continue
        file = root / date / "x20_forward_daily_v1.json"
        if not file.exists():
            missing_days.append(date)
            continue
        obj = json.loads(file.read_text(encoding="utf-8"))
        methods = obj.get("methods") or {}
        recorded = (methods.get(METHOD) or {}).get("races") or []
        for r in recorded:
            if not isinstance(r,dict): continue
            tickets = r.get("tickets")
            if not isinstance(tickets,list) or not tickets: continue
            timestamp, cutoff = r.get("calculated_at"), r.get("cutoff")
            if not timestamp or not cutoff or timestamp >= cutoff: continue
            if not r.get("official",False): continue
            actual = str(r.get("actual") or "").replace("-","")
            if len(actual) != 2: continue
            picks = [str(x).replace("-","") for x in tickets[:5]]
            if len(set(picks)) != len(picks): continue
            paid, refund, stake = int(r.get("paid") or 0),int(r.get("refund") or 0),int(r.get("stake") or 0)
            if stake != len(picks)*100: continue
            if refund: continue # Explicitly exclude refunded/cancelled, report count separately.
            if (actual in picks) != bool(r.get("hit")): continue
            if actual in picks and paid <= 0: continue
            if actual not in picks and paid != 0: continue
            venue = str(r["key"]).split("-")[0]
            rows.append(dict(date=date,venue=venue,key=r["key"],actual=actual,tickets=picks,
                             win_payout_yen=paid,cutoff=cutoff,calculated_at=timestamp))
    return rows,missing_days

def evaluate(rows, subset):
    total=len(rows); stake=100*total*len(subset); payout=0; hits=0; payments=[]; by_venue=defaultdict(lambda:[0,0,0,0])
    for r in rows:
        picks=[r["tickets"][i] for i in subset if len(r["tickets"])>i]
        used=100*len(picks)
        # Incomplete archived list isn't padded; allow actual different total below.
        v=by_venue[r["venue"]];v[0]+=1;v[1]+=used
        if r["actual"] in picks:
            p=r["win_payout_yen"];payout+=p;hits+=1;payments.append(p);v[2]+=p;v[3]+=1
    stake=sum(v[1] for v in by_venue.values())
    payments.sort(reverse=True)
    return dict(races=total,stake_yen=stake,payout_yen=payout,profit_yen=payout-stake,hits=hits,
                hit_rate_pct=round(100*hits/total,3) if total else None,
                roi_pct=round(100*payout/stake,3) if stake else None,
                roi_without_top1=round(100*(payout-sum(payments[:1]))/stake,3) if stake else None,
                roi_without_top3=round(100*(payout-sum(payments[:3]))/stake,3) if stake else None,
                venues={v:dict(races=x[0],stake_yen=x[1],payout_yen=x[2],hits=x[3],
                               roi_pct=round(100*x[2]/x[1],3) if x[1] else None)
                        for v,x in sorted(by_venue.items())})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    rows,missing_days=get_rows(a.source_root,"2026-12-14","2026-12-24")
    train=[r for r in rows if r["date"]<=TRAIN_END]
    test=[r for r in rows if TEST_START<=r["date"]<=TEST_END]
    if len(train)<100 or len(test)<50:
        raise SystemExit(f"Insufficient authentic x20 records train={len(train)} test={len(test)}")
    combos=list(itertools.chain.from_iterable(itertools.combinations(range(5),n) for n in range(1,6)))
    results=[(s,evaluate(train,s)) for s in combos]
    # Pick by per race net gain rather than ROI (discourages tiny stake mirages).
    best=max(results,key=lambda item:(item[1]["profit_yen"],item[1]["roi_pct"] or -1))
    report=dict(status="retrospective_research_only",source="saved_x20_exacta_top5",
                method="rank_subset_ablation",caution="Not EV calibration; no prospective guarantee.",
                dates_train=["2026-12-14",TRAIN_END],dates_test=[TEST_START,TEST_END],
                missing_days=missing_days,records_train=len(train),records_test=len(test),
                rank_subsets_train=[dict(ranks=[i+1 for i in s],**e) for s,e in results],
                selected_ranks=[i+1 for i in best[0]],selected_train=best[1],
                selected_holdout=evaluate(test,best[0]),
                baseline_top5_train=evaluate(train,(0,1,2,3,4)),
                baseline_top5_holdout=evaluate(test,(0,1,2,3,4)),
                baseline_top1_holdout=evaluate(test,(0,)),
                baseline_top3_holdout=evaluate(test,(0,1,2)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("records_train","records_test","selected_ranks","selected_train",
                              "selected_holdout","baseline_top5_holdout")},ensure_ascii=False))
if __name__=="__main__": main()
