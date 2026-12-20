"""Calibrate X20 exacta ordering with forward-only venue/lane relative factors."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from collections import defaultdict
from pathlib import Path

import venue_lane_axis_research as base

INDEPENDENT_REF = "origin/research-independent-live"
ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)
STAKE = 100


def metric_blank():
    return {
        "races": 0,
        "exacta_hits": 0,
        "stake": 0,
        "revenue": 0,
        "first_axis_hits": 0,
        "pair_both_top2": 0,
        "pair_both_top3": 0,
    }


def add(target, row):
    for key in metric_blank():
        target[key] += row.get(key, 0)


def pct(value, total):
    return round(100 * value / total, 2) if total else None


def rates(row):
    return dict(
        row,
        exacta_hit_pct=pct(row["exacta_hits"], row["races"]),
        roi_pct=pct(row["revenue"], row["stake"]),
        first_axis_hit_pct=pct(row["first_axis_hits"], row["races"]),
        pair_both_top2_pct=pct(row["pair_both_top2"], row["races"]),
        pair_both_top3_pct=pct(row["pair_both_top3"], row["races"]),
    )


def exacta_payout(result):
    if not isinstance(result, dict) or result.get("status") != "confirmed":
        return None
    for table in result.get("tables", []):
        for row in table:
            if not isinstance(row, list) or len(row) < 3 or str(row[0]).strip() != "2連単":
                continue
            lanes = re.findall(r"[1-6]", str(row[1]))
            payout = re.sub(r"[^0-9]", "", str(row[2]))
            if len(lanes) == 2 and payout:
                return "-".join(lanes), int(payout)
    return None


ARTICLE_MEAN = {
    lane: sum(base.ARTICLE_WIN_PCT[venue][lane - 1] for venue in base.VENUES)
    / (100.0 * len(base.VENUES))
    for lane in range(1, 7)
}


def safe_ratio(value, denominator):
    return value / denominator if denominator > 0 else 1.0


def lane_factors(venue_stats, global_stats, venue):
    out = {}
    for lane in range(1, 7):
        row = venue_stats[venue][lane]
        global_row = global_stats[lane]
        n = row["n"]
        article = base.ARTICLE_WIN_PCT[venue][lane - 1] / 100.0
        venue_win = (row["wins"] + base.ARTICLE_PRIOR_STRENGTH * article) / (
            n + base.ARTICLE_PRIOR_STRENGTH
        )
        national_win = (
            global_row["wins"] + base.ARTICLE_PRIOR_STRENGTH * ARTICLE_MEAN[lane]
        ) / (global_row["n"] + base.ARTICLE_PRIOR_STRENGTH)
        national_top2 = (
            global_row["top2"] / global_row["n"]
            if global_row["n"] else base.DEFAULT_TOP2[lane]
        )
        venue_top2 = (
            row["top2"] + base.GLOBAL_PRIOR_STRENGTH * national_top2
        ) / (n + base.GLOBAL_PRIOR_STRENGTH)
        out[lane] = {
            "first_factor": safe_ratio(venue_win, national_win),
            "second_factor": safe_ratio(venue_top2, national_top2),
        }
    return out


def calibrated_top(rows, factors, alpha):
    scored = []
    for index, row in enumerate(rows[:5]):
        combination = str(row.get("combination", ""))
        match = re.fullmatch(r"([1-6])-([1-6])", combination)
        probability = row.get("model_probability")
        if not match or not isinstance(probability, (int, float)):
            continue
        first, second = map(int, match.groups())
        venue_factor = (
            factors[first]["first_factor"] ** alpha
            * factors[second]["second_factor"] ** (0.5 * alpha)
        )
        scored.append((float(probability) * venue_factor, index, combination))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return scored[0][2] if scored else None


def evaluate(target, prediction, outcome, finish):
    if not prediction or not outcome:
        return
    first, second = map(int, prediction.split("-"))
    winning, payout = outcome
    target["races"] += 1
    target["stake"] += STAKE
    if prediction == winning:
        target["exacta_hits"] += 1
        target["revenue"] += payout
    winner = next(lane for lane, position in finish.items() if position == 1)
    target["first_axis_hits"] += int(first == winner)
    target["pair_both_top2"] += int(finish[first] <= 2 and finish[second] <= 2)
    target["pair_both_top3"] += int(finish[first] <= 3 and finish[second] <= 3)


def aggregate(days, daily):
    totals = {alpha: metric_blank() for alpha in ALPHAS}
    for day in days:
        for alpha in ALPHAS:
            add(totals[alpha], daily.get(day, {}).get(alpha, {}))
    return totals


def walkforward(days, daily, warmup_days=3, minimum_races=100):
    total = metric_blank()
    decisions = []
    for index, day in enumerate(days):
        if index < warmup_days:
            decisions.append({"day": day, "decision": "warmup"})
            continue
        prior = aggregate(days[:index], daily)
        eligible = [
            (alpha, row) for alpha, row in prior.items()
            if row["races"] >= minimum_races
        ]
        if not eligible:
            decisions.append({"day": day, "decision": "insufficient_history"})
            continue
        eligible.sort(
            key=lambda pair: (
                rates(pair[1])["roi_pct"] or -1,
                rates(pair[1])["exacta_hit_pct"] or -1,
                -pair[0],
            ),
            reverse=True,
        )
        alpha = eligible[0][0]
        result = daily.get(day, {}).get(alpha)
        if not result:
            decisions.append({"day": day, "decision": "selected_unavailable", "alpha": alpha})
            continue
        add(total, result)
        decisions.append({"day": day, "decision": "selected", "alpha": alpha, "result": result})
    return decisions, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-06")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/venue_lane_x20_calibration_v1.json")
    args = parser.parse_args()

    days = base.date_range(
        dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    )
    venue_stats = defaultdict(lambda: defaultdict(base.blank))
    global_stats = defaultdict(base.blank)
    daily = {}
    coverage = {}
    shadow_by_day = {}

    for day in days:
        official = base.day_results(day)
        by_key = {row["key"]: row for row in official}
        x20 = base.git_json(INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
        day_metrics = {alpha: metric_blank() for alpha in ALPHAS}
        counts = {"official": len(official), "x20": 0, "evaluated": 0}
        factor_cache = {}
        day_shadow = []

        for race in x20.get("races", []):
            key = str(race.get("key", ""))
            venue = key.split("-", 1)[0]
            official_row = by_key.get(key)
            method = race.get("research_exacta_x20", {})
            ranked = method.get("ranked", []) if isinstance(method, dict) else []
            if (
                venue not in base.VENUES
                or len(ranked) != 5
                or method.get("retrospective")
            ):
                continue
            counts["x20"] += 1
            if venue not in factor_cache:
                factor_cache[venue] = lane_factors(
                    venue_stats, global_stats, venue
                )
            baseline_prediction = calibrated_top(
                ranked, factor_cache[venue], 0.0
            )
            calibrated_prediction = calibrated_top(
                ranked, factor_cache[venue], 0.25
            )
            day_shadow.append({
                "key": key,
                "venue": venue,
                "venue_name": base.VENUES[venue],
                "baseline_x20": baseline_prediction,
                "venue_calibrated_025": calibrated_prediction,
                "changed": baseline_prediction != calibrated_prediction,
            })
            if not official_row:
                continue
            result = base.git_json(base.LIVE_REF, f"live/{day}/results/{key}.json")
            outcome = exacta_payout(result)
            if not outcome:
                continue
            counts["evaluated"] += 1
            for alpha in ALPHAS:
                prediction = calibrated_top(ranked, factor_cache[venue], alpha)
                evaluate(
                    day_metrics[alpha], prediction, outcome, official_row["finish"]
                )

        if day_shadow:
            shadow_by_day[day] = day_shadow
        if any(row["races"] for row in day_metrics.values()):
            daily[day] = day_metrics
            coverage[day] = counts

        # Freeze each day's predictions before updating with that day's outcomes.
        for row in official:
            base.add_race(
                venue_stats, global_stats, row["venue"], row["finish"]
            )

    available = sorted(daily)
    totals = aggregate(available, daily)
    summary = {str(alpha): rates(row) for alpha, row in totals.items()}
    decisions, selected = walkforward(available, daily)
    baseline = rates(totals[0.0])
    nonzero = [(alpha, rates(totals[alpha])) for alpha in ALPHAS if alpha > 0]
    nonzero.sort(
        key=lambda pair: (
            pair[1]["roi_pct"] or -1,
            pair[1]["exacta_hit_pct"] or -1,
            -pair[0],
        ),
        reverse=True,
    )
    best_alpha, best = nonzero[0]
    roi_lift = (
        best["roi_pct"] - baseline["roi_pct"]
        if best["roi_pct"] is not None and baseline["roi_pct"] is not None else None
    )
    top3_lift = (
        best["pair_both_top3_pct"] - baseline["pair_both_top3_pct"]
        if best["pair_both_top3_pct"] is not None
        and baseline["pair_both_top3_pct"] is not None else None
    )
    eligible = (
        best["races"] >= 1000
        and roi_lift is not None and roi_lift >= 2.0
        and top3_lift is not None and top3_lift >= 1.0
        and best["first_axis_hit_pct"] >= baseline["first_axis_hit_pct"]
    )
    latest_shadow_day = max(shadow_by_day, default=None)
    latest_shadow = shadow_by_day.get(latest_shadow_day, [])
    report = {
        "policy": "venue-lane-x20-relative-calibration-v1",
        "research_only": True,
        "production_changed": False,
        "scope": "all matched frozen X20 forecasts and confirmed official results",
        "date_range": [args.start, args.end],
        "available_days": available,
        "alpha_definition": {
            "0.0": "unmodified X20 baseline",
            "positive": "X20 pair probability multiplied by venue first-lane factor^alpha and second-lane top2 factor^(alpha/2)",
        },
        "coverage": coverage,
        "shadow_latest": {
            "day": latest_shadow_day,
            "races": latest_shadow,
            "race_count": len(latest_shadow),
            "changed_count": sum(row["changed"] for row in latest_shadow),
            "policy": "venue-calibrated-alpha-0.25 research shadow; no production write",
        },
        "fixed_alpha_results": summary,
        "best_nonzero_fixed_alpha": {
            "alpha": best_alpha,
            "result": best,
            "roi_lift_pp": round(roi_lift, 2) if roi_lift is not None else None,
            "pair_top3_lift_pp": round(top3_lift, 2) if top3_lift is not None else None,
        },
        "walkforward": {
            "decisions": decisions,
            "total": rates(selected),
        },
        "adoption_gate": {
            "minimum_races": 1000,
            "minimum_roi_lift_pp": 2.0,
            "minimum_pair_top3_lift_pp": 1.0,
            "no_first_axis_degradation": True,
            "eligible": eligible,
            "decision": "manual_review_required" if eligible else "research_continue",
        },
        "limitations": [
            "Calibration only reorders the five frozen X20 pairs; it creates no unseen pair.",
            "Venue factors are updated after each full day, never within the predicted day.",
            "Wind, tide and individual race conditions remain in the underlying X20 model.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "days": len(available),
        "baseline": baseline,
        "best": report["best_nonzero_fixed_alpha"],
        "walkforward": report["walkforward"]["total"],
        "gate": report["adoption_gate"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
