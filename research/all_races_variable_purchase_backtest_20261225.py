#!/usr/bin/env python3
"""Full-race backtest for variable purchase counts across saved methods.

The denominator is every confirmed official result in the date range. Saved
prediction rows are joined by date and race key. Missing prediction rows remain
in the denominator and are reported separately; they are never silently
removed. This is research-only and does not modify production.
"""
import argparse
import json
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


def official_races(live_root):
    races = set()
    missing_days = []
    for date in DATES:
        directory = live_root / "live" / date / "results"
        if not directory.exists():
            missing_days.append(date)
            continue
        found = 0
        for path in directory.glob("*.json"):
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if obj.get("status") != "confirmed":
                continue
            venue, race = obj.get("venue"), obj.get("race")
            if venue is None or race is None:
                continue
            races.add((date, f"{int(venue):02d}-{int(race):02d}"))
            found += 1
        if not found:
            missing_days.append(date)
    return races, missing_days


def unique_rows(rows):
    seen = set()
    result = []
    for row in rows:
        ident = (row["date"], row["key"])
        if ident in seen:
            continue
        seen.add(ident)
        result.append(row)
    return result


def add_full_race_metrics(metrics, official_set, rows):
    predicted_set = {(row["date"], row["key"]) for row in rows}
    hits = metrics["hits"]
    metrics["official_races"] = len(official_set)
    metrics["prediction_races"] = len(predicted_set)
    metrics["missing_prediction_races"] = len(official_set - predicted_set)
    metrics["prediction_coverage_all_races_pct"] = (
        round(100 * len(predicted_set) / len(official_set), 3)
        if official_set else None
    )
    metrics["hit_rate_all_races_pct"] = (
        round(100 * hits / len(official_set), 3)
        if official_set else None
    )
    metrics["prediction_keys_outside_official_results"] = len(
        predicted_set - official_set
    )
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--live-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    official_set, missing_result_days = official_races(args.live_root)
    if not official_set:
        raise SystemExit("No confirmed official races found")
    official_by_date = {
        date: sum(1 for race_date, _ in official_set if race_date == date)
        for date in DATES
    }
    official_venue_count = len({key.split("-")[0] for _, key in official_set})

    probe = []
    for date in DATES:
        path = args.source_root / date / "x20_forward_daily_v1.json"
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        probe.extend((obj.get("methods") or {}).keys())

    results = {}
    missing_prediction_days = set()
    for method in sorted(set(probe)):
        raw_rows, missing = load_method_rows(args.source_root, method)
        missing_prediction_days.update(missing)
        for legs in sorted({row["legs"] for row in raw_rows}):
            rows = unique_rows([row for row in raw_rows if row["legs"] == legs])
            if not rows:
                continue
            key = f"{method}_{legs}way"
            max_count = min(5, min(len(row["tickets"]) for row in rows))
            counts = {}
            for count in range(1, max_count + 1):
                full_rows = evaluate(rows, count)
                train_rows = [row for row in rows if row["date"] <= TRAIN_END]
                test_rows = [row for row in rows if TEST_START <= row["date"] <= END]
                full = add_full_race_metrics(full_rows, official_set, rows)
                train = evaluate(train_rows, count)
                holdout = evaluate(test_rows, count)
                counts[str(count)] = {
                    "full_period": full,
                    "train_period": train,
                    "holdout_period": holdout,
                }
            results[key] = {
                "source_method": method,
                "market_type": f"{legs}-way",
                "prediction_rows": len(rows),
                "available_ticket_count": max_count,
                "counts": counts,
            }

    report = {
        "status": "retrospective_research_only",
        "date_range": [START, END],
        "official_confirmed_races": len(official_set),
        "official_venue_count": official_venue_count,
        "official_races_by_date": official_by_date,
        "official_result_missing_days": sorted(missing_result_days),
        "prediction_missing_days": sorted(missing_prediction_days),
        "methods": results,
        "denominator_definition": "all confirmed official result files in the date range",
        "primary_metrics": [
            "hit_rate_all_races_pct",
            "roi_pct",
            "prediction_coverage_all_races_pct",
            "profit_yen",
        ],
        "high_payout_contribution_is_supplementary": True,
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {}
    for method, data in results.items():
        summary[method] = {}
        for count, values in data["counts"].items():
            full = values["full_period"]
            summary[method][count] = {
                "official_races": full["official_races"],
                "prediction_races": full["prediction_races"],
                "missing_prediction_races": full["missing_prediction_races"],
                "all_race_hit_rate_pct": full["hit_rate_all_races_pct"],
                "bet_race_hit_rate_pct": full["hit_rate_pct"],
                "roi_pct": full["roi_pct"],
                "profit_yen": full["profit_yen"],
            }
    print(json.dumps({
        "official_confirmed_races": len(official_set),
        "official_venue_count": official_venue_count,
        "official_races_by_date": official_by_date,
        "methods": summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
