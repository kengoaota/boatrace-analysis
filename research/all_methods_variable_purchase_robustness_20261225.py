#!/usr/bin/env python3
"""Robustness audit for all-method variable purchase counts.

Adds time-block, day, venue, and payout-concentration diagnostics to the
full-race backtest. No model selection is performed on the final block.
Research-only.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from all_methods_variable_stakes_20261225 import (
    DATES,
    END,
    START,
    TEST_START,
    TRAIN_END,
    evaluate,
    load_method_rows,
)
from all_races_variable_purchase_backtest_20261225 import official_races

BLOCKS = [
    ("block1", "2026-12-14", "2026-12-17"),
    ("block2", "2026-12-18", "2026-12-21"),
    ("block3", "2026-12-22", "2026-12-25"),
]


def payout_sensitivity(rows, count):
    payouts = sorted(
        [row["payout_yen"] for row in rows if row["actual"] in row["tickets"][:count]],
        reverse=True,
    )
    total = sum(payouts)
    stake = len(rows) * count * 100
    def roi_without(n):
        return round(100 * (total - sum(payouts[:n])) / stake, 3) if stake else None
    return {
        "payout_total_yen": total,
        "top1_share_pct": round(100 * sum(payouts[:1]) / total, 3) if total else None,
        "top3_share_pct": round(100 * sum(payouts[:3]) / total, 3) if total else None,
        "top5_share_pct": round(100 * sum(payouts[:5]) / total, 3) if total else None,
        "roi_without_top1": roi_without(1),
        "roi_without_top3": roi_without(3),
        "roi_without_top5": roi_without(5),
        "top_payouts_yen": payouts[:10],
    }


def period_metrics(rows, count):
    base = evaluate(rows, count)
    base["payout_sensitivity"] = payout_sensitivity(rows, count)
    return base


def stability(rows, count):
    by_date = {}
    for date in sorted({row["date"] for row in rows}):
        subset = [row for row in rows if row["date"] == date]
        by_date[date] = period_metrics(subset, count)
    by_venue = {}
    for venue in sorted({row["venue"] for row in rows}):
        subset = [row for row in rows if row["venue"] == venue]
        by_venue[venue] = period_metrics(subset, count)
    blocks = {}
    for name, start, end in BLOCKS:
        subset = [row for row in rows if start <= row["date"] <= end]
        blocks[name] = period_metrics(subset, count)
    positive_days = sum(
        value["profit_yen"] > 0 for value in by_date.values() if value["races"]
    )
    positive_venues = sum(
        value["profit_yen"] > 0 for value in by_venue.values() if value["races"]
    )
    profitable_blocks = sum(
        value["profit_yen"] > 0 for value in blocks.values() if value["races"]
    )
    roi100_blocks = sum(
        (value["roi_pct"] or 0) >= 100 for value in blocks.values() if value["races"]
    )
    return {
        "daily": by_date,
        "venue": by_venue,
        "time_blocks": blocks,
        "positive_days": positive_days,
        "days_with_predictions": len(by_date),
        "positive_venues": positive_venues,
        "venues_with_predictions": len(by_venue),
        "profitable_blocks": profitable_blocks,
        "roi100_blocks": roi100_blocks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--live-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    official_set, missing_result_days = official_races(args.live_root)
    probe = []
    for date in DATES:
        path = args.source_root / date / "x20_forward_daily_v1.json"
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        probe.extend((obj.get("methods") or {}).keys())

    results = {}
    for method in sorted(set(probe)):
        raw_rows, _ = load_method_rows(args.source_root, method)
        for legs in sorted({row["legs"] for row in raw_rows}):
            rows = [row for row in raw_rows if row["legs"] == legs]
            if not rows:
                continue
            key = f"{method}_{legs}way"
            max_count = min(5, min(len(row["tickets"]) for row in rows))
            counts = {}
            for count in range(1, max_count + 1):
                full = period_metrics(rows, count)
                full["official_races"] = len(official_set)
                full["all_race_hit_rate_pct"] = round(
                    100 * full["hits"] / len(official_set), 3
                ) if official_set else None
                full["prediction_coverage_pct"] = round(
                    100 * len(rows) / len(official_set), 3
                ) if official_set else None
                counts[str(count)] = {
                    "full": full,
                    "stability": stability(rows, count),
                }
            results[key] = {
                "source_method": method,
                "market_type": f"{legs}-way",
                "prediction_rows": len(rows),
                "counts": counts,
            }

    report = {
        "status": "retrospective_research_only",
        "date_range": [START, END],
        "official_confirmed_races": len(official_set),
        "official_result_missing_days": missing_result_days,
        "time_blocks": BLOCKS,
        "methods": results,
        "interpretation": {
            "primary": ["roi_pct", "hit_rate_pct", "all_race_hit_rate_pct"],
            "stability": ["positive_days", "positive_venues", "roi100_blocks"],
            "payout_contribution": "supplementary; not automatic rejection",
        },
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    compact = {}
    for key, data in results.items():
        compact[key] = {}
        for count, value in data["counts"].items():
            full = value["full"]
            stable = value["stability"]
            compact[key][count] = {
                "hit_rate_pct": full["hit_rate_pct"],
                "all_race_hit_rate_pct": full["all_race_hit_rate_pct"],
                "roi_pct": full["roi_pct"],
                "profit_yen": full["profit_yen"],
                "roi_without_top3": full["payout_sensitivity"]["roi_without_top3"],
                "positive_days": stable["positive_days"],
                "days": stable["days_with_predictions"],
                "positive_venues": stable["positive_venues"],
                "venues": stable["venues_with_predictions"],
                "roi100_blocks": stable["roi100_blocks"],
                "blocks": 3,
            }
    print(json.dumps({
        "official_confirmed_races": len(official_set),
        "methods": compact,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
