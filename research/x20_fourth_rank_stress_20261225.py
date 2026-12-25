#!/usr/bin/env python3
"""Research-only stress evaluation of pre-saved x20 exacta fourth-ranked pick.
No new fitting on holdout and no synthetic data. Use genuine x20 archive.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from x20_saved_rank_ablation_20261225 import get_rows, evaluate

RANK = (3,)
BASELINE = (0, 1, 2, 3, 4)


def daily(rows, subset):
    return {d: evaluate([r for r in rows if r["date"] == d], subset)
            for d in sorted({r["date"] for r in rows})}


def leave_out(rows, key, subset):
    vals = sorted({r[key] for r in rows})
    return {v: evaluate([r for r in rows if r[key] != v], subset)
            for v in vals}


def winnings(rows):
    wins = sorted((r["win_payout_yen"], r["date"], r["venue"], r["key"])
                  for r in rows if len(r["tickets"]) > 3 and r["tickets"][3] == r["actual"] )
    return [dict(payout_yen=x[0],date=x[1],venue=x[2],race=x[3]) for x in wins[::-1]]


def pct(x, y):
    return round(100 * x / y, 3) if y else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows, missing = get_rows(args.source_root, "2026-12-14", "2026-12-24")
    train = [r for r in rows if r["date"] <= "2026-12-21"]
    test = [r for r in rows if "2026-12-22" <= r["date"] <= "2026-12-24"]
    if not train or not test:
        raise SystemExit("Genuine x20 saved rank data unavailable")
    train_four = evaluate(train, RANK)
    test_four = evaluate(test, RANK)
    test_five = evaluate(test, BASELINE)
    per_day = daily(test, RANK)
    per_day_base = daily(test, BASELINE)
    wins = winnings(test)
    positive_days = sum(x["profit_yen"] > 0 for x in per_day.values())
    profitable_venues = sum(x["payout_yen"] > x["stake_yen"] for x in test_four["venues"].values())
    test_venues = len(test_four["venues"])
    result = {
        "status": "retrospective_research_only",
        "source": "genuine_saved_x20_exacta_top5",
        "selected_rank": 4,
        "selection_locked_before_holdout": True,
        "train_fourth": train_four,
        "holdout_fourth": test_four,
        "holdout_five": test_five,
        "holdout_daily_fourth": per_day,
        "holdout_daily_five": per_day_base,
        "holdout_leave_one_day_out_fourth": leave_out(test, "date", RANK),
        "holdout_leave_one_venue_out_fourth": leave_out(test, "venue", RANK),
        "holdout_top_winning_payouts": wins[:10],
        "holdout_profitable_days": positive_days,
        "holdout_days": len(per_day),
        "holdout_profitable_venues": profitable_venues,
        "holdout_venues": test_venues,
        "coverage_warning": "Contains only pre-cutoff saved and settled x20 rows, not all national races.",
        "inference_warning": "Only 3 holdout days; cannot conclude stability or 100% future ROI.",
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    summary = {
        "train_roi_pct":train_four["roi_pct"],"holdout_roi_pct":test_four["roi_pct"],
        "baseline_five_roi_pct":test_five["roi_pct"], "days_profitable":positive_days,
        "total_days":len(per_day),"venues_profitable":profitable_venues,
        "total_venues":test_venues,
        "daily":{d: {"races":x["races"],"roi_pct":x["roi_pct"],"profit_yen":x["profit_yen"]}
                 for d,x in per_day.items()},
        "roi_without_top1":test_four["roi_without_top1"],
        "roi_without_top3":test_four["roi_without_top3"],
        "top_payouts":wins[:5],
        "missing_days":missing,
    }
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
