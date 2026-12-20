"""Forward-only exacta five-ticket research toward an 80% hit-rate target.

The selector blends frozen market rankings with venue-conditioned historical exacta
pair frequencies. Statistics are updated only after a complete day is evaluated.
This file is research-only and never writes production predictions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path

import exacta_full30_selector as full
import exacta_hit_rate_optimizer as hit

STAKE = 500
ALPHAS = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20)
CONSENSUS_WEIGHT = 0.35
PAIR_PRIOR_STRENGTH = 8.0
GLOBAL_PAIR_STRENGTH = 20.0
TARGET_HIT_PCT = 80.0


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


def normalize(values):
    peak = max(values.values(), default=0.0)
    return {key: value / peak for key, value in values.items()} if peak else {}


def ordered(values):
    return sorted(values, key=lambda key: (-values[key], key))


def prior_pair_prob(venue, ticket, venue_stats, global_stats):
    global_n = sum(global_stats.values())
    global_p = (global_stats.get(ticket, 0.0) + 1.0) / (global_n + 30.0)
    venue_n = sum(venue_stats.get(venue, {}).values())
    venue_p = (
        venue_stats.get(venue, {}).get(ticket, 0.0)
        + GLOBAL_PAIR_STRENGTH * global_p
    ) / (venue_n + GLOBAL_PAIR_STRENGTH)
    return max(venue_p, 1e-12)


def tickets_for(sources, venue, venue_stats, global_stats, alpha):
    market = normalize(sources.get("exacta_market", {}))
    marginal = normalize(sources.get("trifecta_market_marginal", {}))
    exacta_15 = normalize(sources.get("exacta_market_15m", {}))
    marginal_15 = normalize(sources.get("trifecta_market_marginal_15m", {}))
    x20 = normalize(sources.get("exacta_x20", {}))
    candidate_set = set().union(
        market, marginal, exacta_15, marginal_15, x20
    )
    if not candidate_set:
        return []
    scored = []
    for ticket in candidate_set:
        market_score = market.get(ticket, 0.0)
        cross = (
            marginal.get(ticket, 0.0)
            + exacta_15.get(ticket, 0.0)
            + marginal_15.get(ticket, 0.0)
            + 0.5 * x20.get(ticket, 0.0)
        ) / 3.5
        base = (1.0 - CONSENSUS_WEIGHT) * market_score + CONSENSUS_WEIGHT * cross
        empirical = prior_pair_prob(venue, ticket, venue_stats, global_stats)
        score = max(base, 1e-12) * (empirical ** alpha)
        scored.append((score, base, ticket))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
    return [row[2] for row in scored[:5]]


def update_stats(venue_stats, global_stats, venue, winning):
    venue_stats[venue][winning] += 1
    global_stats[winning] += 1


def evaluate(tickets, winning, payout):
    row = blank()
    if len(tickets) != 5:
        return row
    row["settled"] = 1
    row["stake"] = STAKE
    if winning in tickets:
        row["hits"] = 1
        row["revenue"] = payout
    return row


def date_range(start, end):
    return [
        (start + dt.timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/exacta_80_target_v1.json")
    args = parser.parse_args()

    daily = {}
    details_by_day = {}
    available_days = date_range(
        dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    )
    venue_stats = defaultdict(lambda: defaultdict(float))
    global_stats = defaultdict(float)

    for day in available_days:
        market = hit.common.git_json(full.LIVE_REF, f"live/{day}/exacta_latest.json") or {}
        x20 = hit.common.git_json(full.INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
        x20_by_key = {
            str(row.get("key")): row
            for row in x20.get("races", [])
            if isinstance(row, dict)
        }
        day_metrics = {str(alpha): blank() for alpha in ALPHAS}
        day_details = {str(alpha): [] for alpha in ALPHAS}

        for race in market.get("races", []):
            key = str(race.get("key", ""))
            outcome = hit.common.exacta_result(day, key)
            if not outcome:
                continue
            winning, payout = outcome
            sources = full.source_rows(day, race, x20_by_key)
            if not sources.get("exacta_market"):
                continue
            venue = key.split("-", 1)[0]
            for alpha in ALPHAS:
                tickets = tickets_for(
                    sources, venue, venue_stats, global_stats, alpha
                )
                row = evaluate(tickets, winning, payout)
                add(day_metrics[str(alpha)], row)
                day_details[str(alpha)].append({
                    "key": key,
                    "tickets": tickets,
                    "winning": winning,
                    "hit": winning in tickets,
                    "payout": payout,
                })

        if any(row["settled"] for row in day_metrics.values()):
            daily[day] = day_metrics
            details_by_day[day] = day_details

        # Freeze daily forecasts, then update priors using confirmed outcomes.
        for race in market.get("races", []):
            key = str(race.get("key", ""))
            outcome = hit.common.exacta_result(day, key)
            if not outcome:
                continue
            update_stats(
                venue_stats,
                global_stats,
                key.split("-", 1)[0],
                outcome[0],
            )

    days = sorted(daily)
    aggregate = {str(alpha): blank() for alpha in ALPHAS}
    for day in days:
        for alpha in ALPHAS:
            add(aggregate[str(alpha)], daily[day][str(alpha)])

    summary = {alpha: rates(row) for alpha, row in aggregate.items()}
    ranked = sorted(
        summary.items(),
        key=lambda pair: (
            pair[1]["hit_pct"] if pair[1]["hit_pct"] is not None else -1,
            pair[1]["roi_pct"] if pair[1]["roi_pct"] is not None else -1,
            -float(pair[0]),
        ),
        reverse=True,
    )
    best_alpha, best = ranked[0] if ranked else (None, {})
    latest_day = days[-1] if days else None
    latest_details = (
        details_by_day.get(latest_day, {}).get(best_alpha, [])
        if latest_day and best_alpha is not None else []
    )

    report = {
        "policy": "exacta-80-target-venue-pair-blend-v1",
        "research_only": True,
        "production_changed": False,
        "objective": "reach 80% five-ticket exacta hit rate with forward-only evaluation",
        "target_hit_pct": TARGET_HIT_PCT,
        "date_range": [args.start, args.end],
        "available_days": days,
        "parameters": {
            "consensus_weight": CONSENSUS_WEIGHT,
            "pair_prior_strength": PAIR_PRIOR_STRENGTH,
            "global_pair_strength": GLOBAL_PAIR_STRENGTH,
            "alphas": list(ALPHAS),
        },
        "fixed_alpha_results": summary,
        "best_fixed_alpha": {
            "alpha": float(best_alpha) if best_alpha is not None else None,
            "result": best,
            "target_gap_pp": round(
                TARGET_HIT_PCT - best["hit_pct"], 2
            ) if best.get("hit_pct") is not None else None,
        },
        "latest_day": latest_day,
        "latest_day_details": latest_details,
        "adoption_gate": {
            "target_hit_pct": TARGET_HIT_PCT,
            "eligible": bool(
                best.get("settled", 0) >= 1000
                and best.get("hit_pct") is not None
                and best["hit_pct"] >= TARGET_HIT_PCT
            ),
            "decision": "research_continue",
        },
        "limitations": [
            "The selector uses only saved pre-cutoff forecasts and prior confirmed days.",
            "Venue pair priors are updated after each full day.",
            "This report does not change production predictions.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps({
        "days": len(days),
        "best_fixed_alpha": report["best_fixed_alpha"],
        "latest_day": latest_day,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
