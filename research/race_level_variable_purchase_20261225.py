#!/usr/bin/env python3
"""Research-only race-level variable purchase selector.

Uses only pre-cutoff market concentration features to select 1..5 saved
candidate tickets. Market probabilities are uncalibrated and used only for
tight/volatile classification. The policy is fitted on 12/14-21 and evaluated
once on 12/22-25 for every saved method.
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
    load_method_rows,
)


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_market_features(live_root):
    result = {}
    missing_days = []
    for date in DATES:
        path = live_root / "live" / date / "exacta_latest.json"
        if not path.exists():
            missing_days.append(date)
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        for race in obj.get("races") or []:
            if not isinstance(race, dict):
                continue
            key = race.get("key")
            cutoff = race.get("cutoff")
            if not key or not cutoff:
                continue
            methods = race.get("methods") or {}
            market = methods.get("exacta_market") or methods.get("trifecta_market_marginal")
            ranked = (market or {}).get("ranked") or []
            if not ranked:
                continue
            ranked = [row for row in ranked if isinstance(row, dict)]
            probs = [as_float(row.get("market_probability")) for row in ranked]
            probs = [p for p in probs if p is not None and p >= 0]
            if not probs:
                continue
            p1 = probs[0]
            p2 = probs[1] if len(probs) > 1 else 0.0
            p3 = probs[2] if len(probs) > 2 else 0.0
            result[(date, key)] = {
                "p1": p1,
                "p2": p2,
                "p3": p3,
                "top3_sum": p1 + p2 + p3,
                "gap12": p1 - p2,
                "ranked_count": len(probs),
                "calculated_at": race.get("calculated_at"),
                "cutoff": cutoff,
            }
    return result, missing_days


def variable_metrics(rows, market, policy):
    stake = payout = hits = bets = 0
    counts = []
    fallback = 0
    for row in rows:
        feature = market.get((row["date"], row["key"]))
        if feature is None:
            count = policy["fallback_count"]
            fallback += 1
        else:
            p1 = feature["p1"]
            if p1 >= policy["high_threshold"]:
                count = policy["high_count"]
            elif p1 >= policy["low_threshold"]:
                count = policy["mid_count"]
            else:
                count = policy["low_count"]
        count = max(1, min(count, len(row["tickets"])))
        counts.append(count)
        bets += count
        stake += count * 100
        if row["actual"] in row["tickets"][:count]:
            hits += 1
            payout += row["payout_yen"]
    payments = sorted(
        [row["payout_yen"] for row in rows
         if row["actual"] in row["tickets"][:(
             policy["fallback_count"] if market.get((row["date"], row["key"])) is None
             else (
                 policy["high_count"] if market[(row["date"], row["key"])]["p1"] >= policy["high_threshold"]
                 else policy["mid_count"] if market[(row["date"], row["key"])]["p1"] >= policy["low_threshold"]
                 else policy["low_count"]
             )
         )]],
        reverse=True,
    )
    total_payout = sum(payments)
    return {
        "races": len(rows),
        "bets": bets,
        "stake_yen": stake,
        "payout_yen": payout,
        "profit_yen": payout - stake,
        "hits": hits,
        "hit_rate_pct": round(100 * hits / len(rows), 3) if rows else None,
        "roi_pct": round(100 * payout / stake, 3) if stake else None,
        "roi_without_top1": round(100 * (total_payout - sum(payments[:1])) / stake, 3) if stake else None,
        "roi_without_top3": round(100 * (total_payout - sum(payments[:3])) / stake, 3) if stake else None,
        "fallback_market_features": fallback,
        "count_distribution": {str(n): counts.count(n) for n in sorted(set(counts))},
    }


def policies():
    output = []
    count_sets = [(1, 2, 5), (1, 3, 5), (1, 2, 4), (1, 3, 4), (2, 3, 5)]
    for high in (0.20, 0.25, 0.30, 0.35, 0.40):
        for low in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            if low >= high:
                continue
            for high_count, mid_count, low_count in count_sets:
                output.append({
                    "name": f"p1_{high:.2f}_{low:.2f}_{high_count}{mid_count}{low_count}",
                    "high_threshold": high,
                    "low_threshold": low,
                    "high_count": high_count,
                    "mid_count": mid_count,
                    "low_count": low_count,
                    "fallback_count": mid_count,
                })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--live-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    market, missing_market_days = load_market_features(args.live_root)
    all_policies = policies()
    results = {}

    probe = []
    for date in DATES:
        path = args.source_root / date / "x20_forward_daily_v1.json"
        if path.exists():
            obj = json.loads(path.read_text(encoding="utf-8"))
            probe.extend((obj.get("methods") or {}).keys())

    for method in sorted(set(probe)):
        raw_rows, _ = load_method_rows(args.source_root, method)
        for legs in sorted({row["legs"] for row in raw_rows}):
            rows = [row for row in raw_rows if row["legs"] == legs]
            if not rows:
                continue
            key = f"{method}_{legs}way"
            train = [row for row in rows if row["date"] <= TRAIN_END]
            test = [row for row in rows if TEST_START <= row["date"] <= END]
            candidates = []
            for policy in all_policies:
                train_metrics = variable_metrics(train, market, policy)
                test_metrics = variable_metrics(test, market, policy)
                if train_metrics["roi_pct"] is None:
                    continue
                score = float(train_metrics["roi_pct"]) * float(train_metrics["hit_rate_pct"] or 0)
                candidates.append((score, float(train_metrics["roi_pct"]), policy, train_metrics, test_metrics))
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            best = candidates[0] if candidates else None
            static = {}
            for count in range(1, min(5, min(len(r["tickets"]) for r in rows)) + 1):
                static_policy = {
                    "high_threshold": 1.0,
                    "low_threshold": 0.0,
                    "high_count": count,
                    "mid_count": count,
                    "low_count": count,
                    "fallback_count": count,
                }
                static[str(count)] = {
                    "train": variable_metrics(train, market, static_policy),
                    "holdout": variable_metrics(test, market, static_policy),
                }
            results[key] = {
                "source_method": method,
                "market_type": f"{legs}-way",
                "records": len(rows),
                "market_feature_coverage_pct": round(
                    100 * sum((row["date"], row["key"]) in market for row in rows) / len(rows), 3
                ),
                "selected_policy": best[2] if best else None,
                "selected_train": best[3] if best else None,
                "selected_holdout": best[4] if best else None,
                "static_counts": static,
                "top_train_policies": [
                    {
                        "policy": item[2],
                        "train": item[3],
                        "holdout": item[4],
                    }
                    for item in candidates[:5]
                ],
            }

    report = {
        "status": "retrospective_research_only",
        "date_range": [START, END],
        "train_range": [START, TRAIN_END],
        "holdout_range": [TEST_START, END],
        "market_feature_definition": "pre-cutoff exacta market p1 concentration; uncalibrated classification only",
        "missing_market_days": missing_market_days,
        "methods": results,
        "selection_rule": "maximize train ROI multiplied by train race hit rate; holdout not refit",
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        key: {
            "selected_policy": data["selected_policy"],
            "train": data["selected_train"],
            "holdout": data["selected_holdout"],
            "static_5_holdout": (data["static_counts"].get("5") or {}).get("holdout"),
        }
        for key, data in results.items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
