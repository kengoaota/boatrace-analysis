"""Forward-only optimizer for exacta top-five hit rate.

The objective is hit rate first. ROI is a safety constraint, not the selector.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

import exacta_method_optimizer as common

LIVE_REF = "origin/boatrace-live"
INDEPENDENT_REF = "origin/research-independent-live"
STAKE = 500
SOURCE_ORDER = (
    "exacta_market",
    "trifecta_market_marginal",
    "exacta_x20",
    "exacta_market_15m",
    "trifecta_market_marginal_15m",
)

WEIGHT_CONFIGS = {
    "final_consensus": {
        "exacta_market": 1.0,
        "trifecta_market_marginal": 1.0,
        "exacta_x20": 0.5,
        "exacta_market_15m": 0.25,
        "trifecta_market_marginal_15m": 0.25,
    },
    "all_equal": {name: 1.0 for name in SOURCE_ORDER},
    "x20_balanced": {
        "exacta_market": 1.0,
        "trifecta_market_marginal": 1.0,
        "exacta_x20": 1.0,
        "exacta_market_15m": 0.5,
        "trifecta_market_marginal_15m": 0.5,
    },
    "market_time_consensus": {
        "exacta_market": 1.0,
        "trifecta_market_marginal": 1.0,
        "exacta_x20": 0.0,
        "exacta_market_15m": 0.75,
        "trifecta_market_marginal_15m": 0.75,
    },
    "x20_heavy": {
        "exacta_market": 0.75,
        "trifecta_market_marginal": 0.75,
        "exacta_x20": 1.5,
        "exacta_market_15m": 0.25,
        "trifecta_market_marginal_15m": 0.25,
    },
}
CONFIGS = (
    "baseline_exacta_market",
    "baseline_marginal",
    "baseline_x20",
    "final_consensus",
    "all_equal",
    "x20_balanced",
    "market_time_consensus",
    "x20_heavy",
    "vote_first",
    "round_robin_unique",
)


def blank():
    return {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}


def add(target, row):
    for key in blank():
        target[key] += row.get(key, 0)


def pct(value, total):
    return round(100 * value / total, 2) if total else None


def rates(row):
    return dict(
        row,
        hit_pct=pct(row["hits"], row["settled"]),
        roi_pct=pct(row["revenue"], row["stake"]),
    )


def normalized_candidates(method, probability_key):
    rows = method.get("research_ranked_all") or method.get("ranked", [])
    values = {}
    for index, row in enumerate(rows):
        combination = row.get("combination")
        value = row.get(probability_key)
        if combination and isinstance(value, (int, float)) and value >= 0:
            values[combination] = float(value)
        elif combination:
            values[combination] = 1.0 / (index + 1)
    peak = max(values.values(), default=0)
    return {key: value / peak for key, value in values.items()} if peak else {}


def source_maps(race, x20_by_key):
    methods = race.get("methods", {})
    out = {
        name: normalized_candidates(
            methods.get(name, {}), "market_probability"
        )
        for name in SOURCE_ORDER
        if name != "exacta_x20"
    }
    independent = x20_by_key.get(str(race.get("key", "")), {}).get(
        "research_exacta_x20", {}
    )
    if isinstance(independent, dict) and not independent.get("retrospective"):
        out["exacta_x20"] = common.normalized(
            independent.get("ranked", []), "model_probability"
        )
    else:
        out["exacta_x20"] = {}
    return out


def weighted_rank(sources, weights):
    universe = set().union(*(set(values) for values in sources.values()))
    scores = {}
    for ticket in universe:
        score = 0.0
        support = 0
        for name, values in sources.items():
            if ticket in values and weights.get(name, 0) > 0:
                support += 1
                score += weights[name] * values[ticket]
        scores[ticket] = (score, support)
    return sorted(
        universe,
        key=lambda ticket: (-scores[ticket][0], -scores[ticket][1], ticket),
    )[:5]


def vote_rank(sources):
    universe = set().union(*(set(values) for values in sources.values()))
    return sorted(
        universe,
        key=lambda ticket: (
            -sum(ticket in values for values in sources.values()),
            -sum(values.get(ticket, 0.0) for values in sources.values()),
            ticket,
        ),
    )[:5]


def round_robin(sources):
    ordered = {
        name: sorted(values, key=lambda ticket: (-values[ticket], ticket))
        for name, values in sources.items()
    }
    selected = []
    for depth in range(5):
        for name in SOURCE_ORDER:
            rows = ordered.get(name, [])
            if depth < len(rows) and rows[depth] not in selected:
                selected.append(rows[depth])
                if len(selected) == 5:
                    return selected
    return selected


def tickets_for(config, sources):
    if config == "baseline_exacta_market":
        return weighted_rank(sources, {"exacta_market": 1.0})
    if config == "baseline_marginal":
        return weighted_rank(sources, {"trifecta_market_marginal": 1.0})
    if config == "baseline_x20":
        return weighted_rank(sources, {"exacta_x20": 1.0})
    if config == "vote_first":
        return vote_rank(sources)
    if config == "round_robin_unique":
        return round_robin(sources)
    return weighted_rank(sources, WEIGHT_CONFIGS[config])


def day_metrics(day):
    market = common.git_json(LIVE_REF, f"live/{day}/exacta_latest.json") or {}
    x20 = common.git_json(INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
    x20_by_key = {
        str(row.get("key")): row
        for row in x20.get("races", [])
        if isinstance(row, dict)
    }
    totals = {config: blank() for config in CONFIGS}
    coverage = {config: 0 for config in CONFIGS}
    for race in market.get("races", []):
        key = str(race.get("key", ""))
        outcome = common.exacta_result(day, key)
        if not outcome:
            continue
        winning, payout = outcome
        sources = source_maps(race, x20_by_key)
        if not any(sources.values()):
            continue
        for config in CONFIGS:
            tickets = tickets_for(config, sources)
            if len(tickets) != 5:
                continue
            row = totals[config]
            row["settled"] += 1
            row["stake"] += STAKE
            coverage[config] += 1
            if winning in tickets:
                row["hits"] += 1
                row["revenue"] += payout
    return {name: row for name, row in totals.items() if row["settled"]}, coverage


def aggregate(days, daily):
    out = {config: blank() for config in CONFIGS}
    for day in days:
        for config, row in daily.get(day, {}).items():
            add(out[config], row)
    return out


def walkforward(days, daily, warmup_days=3, minimum_settled=100):
    total = blank()
    decisions = []
    for index, day in enumerate(days):
        if index < warmup_days:
            decisions.append({"day": day, "decision": "warmup"})
            continue
        prior = aggregate(days[:index], daily)
        eligible = [
            (config, row)
            for config, row in prior.items()
            if row["settled"] >= minimum_settled
        ]
        if not eligible:
            decisions.append({"day": day, "decision": "insufficient_history"})
            continue
        eligible.sort(
            key=lambda pair: (
                rates(pair[1])["hit_pct"] or -1,
                rates(pair[1])["roi_pct"] or -1,
                pair[0],
            ),
            reverse=True,
        )
        config = eligible[0][0]
        result = daily.get(day, {}).get(config)
        if not result:
            decisions.append(
                {"day": day, "decision": "selected_unavailable", "config": config}
            )
            continue
        add(total, result)
        decisions.append(
            {"day": day, "decision": "selected", "config": config, "result": result}
        )
    return decisions, total


def date_range(start, end):
    return [
        (start + dt.timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/exacta_hit_rate_optimizer_v1.json")
    args = parser.parse_args()

    daily = {}
    coverage = {}
    for day in date_range(
        dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    ):
        rows, day_coverage = day_metrics(day)
        if rows:
            daily[day] = rows
            coverage[day] = day_coverage

    days = sorted(daily)
    totals = aggregate(days, daily)
    summary = {config: rates(row) for config, row in totals.items()}
    baseline_candidates = [
        summary["baseline_exacta_market"],
        summary["baseline_marginal"],
        summary["baseline_x20"],
    ]
    baseline = max(
        baseline_candidates,
        key=lambda row: (row["hit_pct"] or -1, row["roi_pct"] or -1),
    )
    candidates = [
        (config, row)
        for config, row in summary.items()
        if not config.startswith("baseline_")
    ]
    candidates.sort(
        key=lambda pair: (
            pair[1]["hit_pct"] or -1,
            pair[1]["roi_pct"] or -1,
            pair[0],
        ),
        reverse=True,
    )
    best_config, best = candidates[0]
    decisions, forward_total = walkforward(days, daily)
    forward = rates(forward_total)
    hit_lift = (
        best["hit_pct"] - baseline["hit_pct"]
        if best["hit_pct"] is not None and baseline["hit_pct"] is not None
        else None
    )
    roi_change = (
        best["roi_pct"] - baseline["roi_pct"]
        if best["roi_pct"] is not None and baseline["roi_pct"] is not None
        else None
    )
    eligible = (
        best["settled"] >= 1000
        and hit_lift is not None
        and hit_lift >= 2.0
        and roi_change is not None
        and roi_change >= -3.0
        and forward["settled"] >= 500
        and forward["hit_pct"] is not None
        and forward["hit_pct"] >= baseline["hit_pct"]
    )
    report = {
        "policy": "exacta-top5-hit-rate-first-v1",
        "research_only": True,
        "production_changed": False,
        "objective": "maximize five-ticket hit rate across all settled races",
        "date_range": [args.start, args.end],
        "available_days": days,
        "coverage": coverage,
        "aggregate": summary,
        "best_nonbaseline": {
            "config": best_config,
            "result": best,
            "hit_lift_pp": round(hit_lift, 2) if hit_lift is not None else None,
            "roi_change_pp": round(roi_change, 2) if roi_change is not None else None,
        },
        "walkforward": {"decisions": decisions, "total": forward},
        "adoption_gate": {
            "minimum_settled": 1000,
            "minimum_hit_lift_pp": 2.0,
            "maximum_roi_loss_pp": 3.0,
            "minimum_forward_settled": 500,
            "eligible": eligible,
            "decision": "manual_review_required" if eligible else "research_continue",
        },
        "limitations": [
            "Only combinations present in at least one frozen top-five source can be selected.",
            "Configuration selection uses preceding days only.",
            "Every settled race remains in scope; no favorable-race filtering is used.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "days": len(days),
        "best": report["best_nonbaseline"],
        "forward": forward,
        "gate": report["adoption_gate"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
