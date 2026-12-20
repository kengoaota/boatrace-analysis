"""Forward-only selection audit for the five exacta reference methods.

This is research-only.  It reads immutable daily saved forecasts and settlements
from Git refs, chooses a candidate using *only preceding days*, and never writes
or changes a live prediction.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

LIVE_REF = "origin/boatrace-live"
RESULT_REF = "origin/research-x20-results"
INDEPENDENT_REF = "origin/research-independent-live"
PREFIXES = (
    "exacta_market",
    "trifecta_market_marginal",
    "exacta_market_15m",
    "trifecta_market_marginal_15m",
    "exacta_x20_top5",
    "exacta_exclusion_review",
)


def git_json(ref: str, path: str):
    run = subprocess.run(
        ["git", "show", f"{ref}:{path}"], capture_output=True, text=True, check=False
    )
    return json.loads(run.stdout) if run.returncode == 0 else None


def metrics_from_exacta(day: str):
    data = git_json(LIVE_REF, f"live/{day}/exacta_backtest_day.json") or {}
    out = {}
    for name, value in data.get("metrics", {}).items():
        if not name.startswith(PREFIXES[:-2]) or not name.endswith(("_top1", "_top3", "_top5")):
            continue
        out[name] = {
            "settled": int(value.get("settled") or 0),
            "hits": int(value.get("hits") or 0),
            "stake": int(value.get("stake") or 0),
            "revenue": int(value.get("revenue") or 0),
        }
    return out



def concentration_from_exacta(day: str):
    """Measure first-boat concentration from saved forecasts; no outcome is used."""
    data = git_json(LIVE_REF, f"live/{day}/exacta_latest.json") or {}
    out = {}
    for race in data.get("races", []):
        for name in PREFIXES[:4]:
            ranked = race.get("methods", {}).get(name, {}).get("ranked", [])[:5]
            if not ranked:
                continue
            row = out.setdefault(name, {"races": 0, "top1_first": defaultdict(int), "top5_first": defaultdict(int)})
            row["races"] += 1
            for index, ticket in enumerate(ranked):
                first = str(ticket.get("combination", "")).split("-", 1)[0]
                if first:
                    row["top5_first"][first] += 1
                    if index == 0:
                        row["top1_first"][first] += 1
    return out


def summarize_concentration(by_day):
    total = {}
    for rows in by_day.values():
        for name, row in rows.items():
            merged = total.setdefault(name, {"races": 0, "top1_first": defaultdict(int), "top5_first": defaultdict(int)})
            merged["races"] += row["races"]
            for lane, count in row["top1_first"].items():
                merged["top1_first"][lane] += count
            for lane, count in row["top5_first"].items():
                merged["top5_first"][lane] += count
    out = {}
    for name, row in total.items():
        races = row["races"]
        out[name] = {
            "races": races,
            "top1_first_boat_1_pct": round(100 * row["top1_first"].get("1", 0) / races, 2) if races else None,
            "top5_first_boat_1_share_pct": round(100 * row["top5_first"].get("1", 0) / (5 * races), 2) if races else None,
            "top1_first_counts": dict(sorted(row["top1_first"].items())),
            "top5_first_counts": dict(sorted(row["top5_first"].items())),
        }
    return out


def settled_exacta(result):
    """Return official exacta outcome/payout, or None when not settled."""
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


def metrics_from_independent_hybrid(day: str):
    """Forward-test fixed X20 disagreement thresholds without tuning on results."""
    market = git_json(LIVE_REF, f"live/{day}/exacta_latest.json") or {}
    x20 = git_json(INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
    x20_by_key = {str(row.get("key")): row for row in x20.get("races", []) if isinstance(row, dict)}
    thresholds = (0.20, 0.30, 0.40, 0.50)
    totals = {
        f"exacta_hybrid_independent_{int(threshold * 100)}_top5":
        {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}
        for threshold in thresholds
    }
    for race in market.get("races", []):
        key = str(race.get("key", ""))
        base = race.get("methods", {}).get("exacta_market", {}).get("ranked", [])[:5]
        independent = x20_by_key.get(key, {}).get("research_exacta_x20", {})
        alt = independent.get("ranked", [])[:5] if isinstance(independent, dict) else []
        if len(base) != 5 or len(alt) != 5 or independent.get("retrospective"):
            continue
        # Diversify only a truly concentrated five-ticket market set.
        if sum(str(row.get("combination", "")).startswith("1-") for row in base) < 4:
            continue
        alternatives = [
            row for row in alt
            if not str(row.get("combination", "")).startswith("1-")
            and row.get("combination") not in {x.get("combination") for x in base}
        ]
        if not alternatives:
            continue
        top_prob = float(alt[0].get("model_probability") or 0)
        replace = next((i for i in range(4, -1, -1)
                        if str(base[i].get("combination", "")).startswith("1-")), None)
        outcome = settled_exacta(git_json(LIVE_REF, f"live/{day}/results/{key}.json"))
        if replace is None or not outcome:
            continue
        winning, payout = outcome
        for threshold in thresholds:
            candidate = next((
                row for row in alternatives
                if float(row.get("model_probability") or 0) >= threshold * top_prob
            ), None)
            if not candidate:
                continue
            tickets = [row.get("combination") for row in base]
            tickets[replace] = candidate.get("combination")
            if len(set(tickets)) != 5:
                continue
            row = totals[f"exacta_hybrid_independent_{int(threshold * 100)}_top5"]
            row["settled"] += 1
            row["stake"] += 500
            if winning in tickets:
                row["hits"] += 1
                row["revenue"] += payout
    return {name: row for name, row in totals.items() if row["settled"]}

def metrics_from_display(day: str):
    data = git_json(RESULT_REF, f"{day}/venue_display_daily_v1.json") or {}
    total = {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}
    for venue in data.get("by_venue", {}).values():
        row = venue.get("methods", {}).get("exacta_x20_top5")
        if not isinstance(row, dict):
            continue
        total["settled"] += int(row.get("n") or 0)
        total["hits"] += int(row.get("hits") or 0)
        total["stake"] += int(row.get("stake") or 0)
        total["revenue"] += int(row.get("paid") or 0)
    return {"exacta_x20_top5": total} if total["settled"] else {}


def add(a, b):
    for key in ("settled", "hits", "stake", "revenue"):
        a[key] += b.get(key, 0)
    return a


def rate(row):
    return round(100 * row["revenue"] / row["stake"], 2) if row["stake"] else None


def hit_rate(row):
    return round(100 * row["hits"] / row["settled"], 2) if row["settled"] else None


def totals(history):
    out = defaultdict(lambda: {"settled": 0, "hits": 0, "stake": 0, "revenue": 0})
    for rows in history:
        for name, row in rows.items():
            add(out[name], row)
    return dict(out)


def choose(history, minimum_settled: int):
    candidates = totals(history)
    eligible = [
        (name, row) for name, row in candidates.items()
        if row["settled"] >= minimum_settled and row["stake"] > 0 and rate(row) >= 100.0
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda pair: (rate(pair[1]), pair[1]["settled"], hit_rate(pair[1]), pair[0]), reverse=True)
    return eligible[0][0]


def day_range(start: dt.date, end: dt.date):
    return [(start + dt.timedelta(days=n)).isoformat() for n in range((end - start).days + 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-11")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--warmup-days", type=int, default=3)
    parser.add_argument("--minimum-settled", type=int, default=80)
    parser.add_argument("--out", default="research/exacta_fiveway_walkforward_v1.json")
    args = parser.parse_args()

    days = day_range(dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end))
    daily = {}
    concentration_daily = {}
    for day in days:
        rows = metrics_from_exacta(day)
        rows.update(metrics_from_display(day))
        rows.update(metrics_from_independent_hybrid(day))
        concentration = concentration_from_exacta(day)
        if concentration:
            concentration_daily[day] = concentration
        if rows:
            daily[day] = rows

    ordered = sorted(daily)
    walk = []
    selected = {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}
    for index, day in enumerate(ordered):
        prior_days = ordered[:index]
        if len(prior_days) < args.warmup_days:
            walk.append({"day": day, "decision": "warmup"})
            continue
        name = choose([daily[x] for x in prior_days], args.minimum_settled)
        if not name or name not in daily[day]:
            walk.append({"day": day, "decision": "no_eligible_method"})
            continue
        add(selected, daily[day][name])
        walk.append({"day": day, "decision": "selected", "method": name, "result": daily[day][name]})

    aggregate = totals(daily.values())
    summary = {
        name: dict(row, roi_pct=rate(row), hit_pct=hit_rate(row))
        for name, row in sorted(aggregate.items())
    }
    adoption = [
        name for name, row in aggregate.items()
        if row["settled"] >= 300 and row["stake"] and rate(row) >= 100.0
    ]
    report = {
        "policy": "exacta-fiveway-walkforward-v1",
        "research_only": True,
        "production_eligible": False,
        "scope": "all saved and settled races; no race filtering",
        "date_range": [args.start, args.end],
        "available_days": ordered,
        "minimum_settled_for_walkforward": args.minimum_settled,
        "daily": daily,
        "aggregate": summary,
        "prediction_concentration": summarize_concentration(concentration_daily),
        "anti_concentration_policy": {
            "state": "research_candidate_only",
            "rule": "Do not force a non-1st-boat ticket. Replace only when an independent X20 or exhibition-based probability produces a higher relative-value candidate, then validate forward-only.",
            "reason": "Replacing tickets only to balance boat numbers would lower the market-implied hit probability and is not an edge.",
        },
        "walkforward": walk,
        "walkforward_total": dict(selected, roi_pct=rate(selected), hit_pct=hit_rate(selected)),
        "adoption_gate": {
            "minimum_settled": 300,
            "minimum_roi_pct": 100.0,
            "eligible_methods": sorted(adoption),
            "decision": "no_production_change" if not adoption else "manual_review_required",
        },
        "limitations": [
            "Uses only forecasts saved before each race cutoff and settled official outcomes.",
            "A method is selected only from earlier days; same-day outcomes never select it.",
            "This report does not change the five live methods or their ticket counts.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"days": len(ordered), "methods": len(summary), "gate": report["adoption_gate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
