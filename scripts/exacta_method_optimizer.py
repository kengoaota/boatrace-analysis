"""Research-only, timestamp-safe optimization for each of five exacta methods."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

LIVE_REF = "origin/boatrace-live"
INDEPENDENT_REF = "origin/research-independent-live"
STAKE = 500
FAMILIES = (
    "exacta_market",
    "trifecta_market_marginal",
    "exacta_market_15m",
    "trifecta_market_marginal_15m",
    "exacta_x20",
)


def git_json(ref: str, path: str):
    run = subprocess.run(
        ["git", "show", f"{ref}:{path}"], capture_output=True, text=True, check=False
    )
    return json.loads(run.stdout) if run.returncode == 0 else None


def exacta_result(day: str, key: str):
    result = git_json(LIVE_REF, f"live/{day}/results/{key}.json") or {}
    if result.get("status") != "confirmed":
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


def normalized(rows, probability_key):
    values = {}
    for index, row in enumerate(rows[:5]):
        combination = row.get("combination")
        value = row.get(probability_key)
        if combination and isinstance(value, (int, float)) and value >= 0:
            values[combination] = float(value)
        elif combination:
            values[combination] = 1.0 / (index + 1)
    peak = max(values.values(), default=0)
    return {key: value / peak for key, value in values.items()} if peak else {}


def configurations():
    out = {}
    out["exacta_market"] = [
        (f"secondary={s:.2f},x20={x:.2f}", s, x)
        for s in (0.0, 0.25, 0.50, 1.0)
        for x in (0.0, 0.25, 0.50)
    ]
    out["trifecta_market_marginal"] = list(out["exacta_market"])
    out["exacta_market_15m"] = [
        (f"secondary={s:.2f}", s, 0.0) for s in (0.0, 0.25, 0.50, 1.0)
    ]
    out["trifecta_market_marginal_15m"] = list(out["exacta_market_15m"])
    out["exacta_x20"] = [
        (f"market15={s:.2f},marginal15={x:.2f}", s, x)
        for s in (0.0, 0.25, 0.50)
        for x in (0.0, 0.25, 0.50)
    ]
    return out


CONFIGS = configurations()


def rank(primary, secondary, independent, secondary_weight, independent_weight):
    universe = set(primary) | set(secondary) | set(independent)
    scores = {
        key: primary.get(key, 0.0)
        + secondary_weight * secondary.get(key, 0.0)
        + independent_weight * independent.get(key, 0.0)
        for key in universe
    }
    return sorted(universe, key=lambda key: (-scores[key], key))[:5]


def add(target, row):
    for key in ("settled", "hits", "stake", "revenue"):
        target[key] += row.get(key, 0)


def blank():
    return {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}


def roi(row):
    return round(100 * row["revenue"] / row["stake"], 2) if row["stake"] else None


def hit(row):
    return round(100 * row["hits"] / row["settled"], 2) if row["settled"] else None


def day_metrics(day: str):
    market = git_json(LIVE_REF, f"live/{day}/exacta_latest.json") or {}
    x20_data = git_json(INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
    x20_by_key = {
        str(row.get("key")): row for row in x20_data.get("races", []) if isinstance(row, dict)
    }
    totals = defaultdict(blank)
    coverage = defaultdict(int)

    for race in market.get("races", []):
        key = str(race.get("key", ""))
        outcome = exacta_result(day, key)
        if not outcome:
            continue
        winning, payout = outcome
        methods = race.get("methods", {})
        maps = {
            name: normalized(methods.get(name, {}).get("ranked", []), "market_probability")
            for name in FAMILIES[:4]
        }
        x20_row = x20_by_key.get(key, {}).get("research_exacta_x20", {})
        if isinstance(x20_row, dict) and not x20_row.get("retrospective"):
            maps["exacta_x20"] = normalized(x20_row.get("ranked", []), "model_probability")
        else:
            maps["exacta_x20"] = {}

        sources = {
            "exacta_market": (
                maps["exacta_market"],
                maps["trifecta_market_marginal"],
                maps["exacta_x20"],
            ),
            "trifecta_market_marginal": (
                maps["trifecta_market_marginal"],
                maps["exacta_market"],
                maps["exacta_x20"],
            ),
            # Fifteen-minute predictions use only information frozen at that slot.
            "exacta_market_15m": (
                maps["exacta_market_15m"],
                maps["trifecta_market_marginal_15m"],
                {},
            ),
            "trifecta_market_marginal_15m": (
                maps["trifecta_market_marginal_15m"],
                maps["exacta_market_15m"],
                {},
            ),
            # X20 may use the earlier 15-minute market snapshots, never the later final quote.
            "exacta_x20": (
                maps["exacta_x20"],
                maps["exacta_market_15m"],
                maps["trifecta_market_marginal_15m"],
            ),
        }
        for family, (primary, secondary, independent) in sources.items():
            if not primary:
                continue
            coverage[family] += 1
            for label, secondary_weight, independent_weight in CONFIGS[family]:
                tickets = rank(
                    primary, secondary, independent, secondary_weight, independent_weight
                )
                if len(tickets) != 5:
                    continue
                row = totals[f"{family}|{label}"]
                row["settled"] += 1
                row["stake"] += STAKE
                if winning in tickets:
                    row["hits"] += 1
                    row["revenue"] += payout
    return dict(totals), dict(coverage)


def aggregate(days, daily):
    totals = defaultdict(blank)
    for day in days:
        for name, row in daily.get(day, {}).items():
            add(totals[name], row)
    return dict(totals)


def family_of(name):
    return name.split("|", 1)[0]


def walkforward(days, daily, warmup_days, minimum_settled):
    selected = {family: blank() for family in FAMILIES}
    decisions = []
    for index, day in enumerate(days):
        if index < warmup_days:
            decisions.append({"day": day, "decision": "warmup"})
            continue
        prior = aggregate(days[:index], daily)
        day_decisions = {}
        for family in FAMILIES:
            candidates = [
                (name, row) for name, row in prior.items()
                if family_of(name) == family and row["settled"] >= minimum_settled
            ]
            if not candidates:
                day_decisions[family] = {"decision": "insufficient_history"}
                continue
            candidates.sort(
                key=lambda pair: (
                    roi(pair[1]) if roi(pair[1]) is not None else -1,
                    hit(pair[1]) if hit(pair[1]) is not None else -1,
                    pair[1]["settled"],
                    pair[0],
                ),
                reverse=True,
            )
            name = candidates[0][0]
            result = daily.get(day, {}).get(name)
            if not result:
                day_decisions[family] = {"decision": "selected_unavailable", "configuration": name}
                continue
            add(selected[family], result)
            day_decisions[family] = {
                "decision": "selected",
                "configuration": name,
                "result": result,
            }
        decisions.append({"day": day, "families": day_decisions})
    return decisions, selected


def date_range(start: dt.date, end: dt.date):
    return [
        (start + dt.timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--warmup-days", type=int, default=3)
    parser.add_argument("--minimum-settled", type=int, default=50)
    parser.add_argument("--out", default="research/exacta_method_optimization_v1.json")
    args = parser.parse_args()

    daily = {}
    coverage = {}
    for day in date_range(dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)):
        rows, day_coverage = day_metrics(day)
        if rows:
            daily[day] = rows
            coverage[day] = day_coverage

    days = sorted(daily)
    totals = aggregate(days, daily)
    forward, selected = walkforward(
        days, daily, args.warmup_days, args.minimum_settled
    )
    summary = {
        name: dict(row, roi_pct=roi(row), hit_pct=hit(row))
        for name, row in sorted(totals.items())
    }
    selected_summary = {
        family: dict(row, roi_pct=roi(row), hit_pct=hit(row))
        for family, row in selected.items()
    }
    eligible = [
        family for family, row in selected.items()
        if row["settled"] >= 300 and row["stake"] and roi(row) >= 100.0
    ]
    report = {
        "policy": "exacta-per-method-timestamp-safe-optimization-v1",
        "research_only": True,
        "production_changed": False,
        "scope": "all saved forecasts with confirmed official results; no race filtering",
        "date_range": [args.start, args.end],
        "available_days": days,
        "timestamp_rules": {
            "final_market": "may blend final market, final marginal and earlier X20",
            "market_15m": "may blend only the two 15-minute market snapshots",
            "x20": "may blend X20 and the earlier 15-minute market snapshots",
        },
        "configurations": {key: [row[0] for row in value] for key, value in CONFIGS.items()},
        "coverage": coverage,
        "aggregate": summary,
        "walkforward": forward,
        "walkforward_by_family": selected_summary,
        "adoption_gate": {
            "minimum_forward_settled": 300,
            "minimum_forward_roi_pct": 100.0,
            "eligible_families": eligible,
            "decision": "no_production_change" if not eligible else "manual_review_required",
        },
        "limitations": [
            "Each day's configuration is selected using prior days only.",
            "No same-day result is used to choose that day's weights.",
            "Missing candidates outside saved top-five snapshots cannot be reconstructed here.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "days": len(days),
        "variants": len(summary),
        "gate": report["adoption_gate"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
