"""Select five exacta tickets from reconstructed full 30-way frozen books."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from itertools import permutations
from collections import defaultdict
from pathlib import Path

import exacta_hit_rate_optimizer as hit

LIVE_REF = "origin/boatrace-live"
INDEPENDENT_REF = "origin/research-independent-live"
STAKE = 500
SOURCES = (
    "exacta_market",
    "trifecta_market_marginal",
    "exacta_market_15m",
    "trifecta_market_marginal_15m",
    "exacta_x20",
)
CONFIGS = (
    "baseline_exacta_market",
    "linear_consensus",
    "sqrt_consensus",
    "borda_consensus",
    "top10_vote",
    "market3_consensus2",
    "marginal3_market2",
    "market4_x20one",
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


def inverse_probabilities(odds):
    values = {
        key: 1.0 / float(value)
        for key, value in odds.items()
        if isinstance(value, (int, float)) and value >= 1
    }
    total = sum(values.values())
    return {key: value / total for key, value in values.items()} if total else {}


def reconstructed_methods(day, race):
    cutoff = str(race.get("cutoff", ""))
    key = str(race.get("key", ""))
    hhmm = cutoff[11:16].replace(":", "") if len(cutoff) >= 16 else ""
    methods = race.get("methods", {})
    out = {}
    record_cache = {}
    for name in SOURCES[:-1]:
        method = methods.get(name, {})
        saved = method.get("research_ranked_all")
        if isinstance(saved, list) and len(saved) == 30:
            out[name] = {
                row["combination"]: float(row["market_probability"])
                for row in saved
                if row.get("combination") and isinstance(row.get("market_probability"), (int, float))
            }
            continue
        slot = int(method.get("source_slot") or (15 if name.endswith("_15m") else 8))
        if not hhmm:
            out[name] = hit.normalized_candidates(method, "market_probability")
            continue
        if slot not in record_cache:
            record_cache[slot] = hit.common.git_json(
                LIVE_REF, f"live/{day}/timed/{key}/{hhmm}-{slot:02d}.json"
            ) or {}
        pages = record_cache[slot].get("pages", {})
        if name.startswith("exacta_market"):
            odds = pages.get("odds2tf", {}).get("exacta", {}).get("odds", {})
            probs = inverse_probabilities(odds) if isinstance(odds, dict) else {}
        else:
            odds = pages.get("odds3t", {}).get("odds", {})
            triple = inverse_probabilities(odds) if isinstance(odds, dict) else {}
            probs = defaultdict(float)
            for combination, probability in triple.items():
                parts = combination.split("-")
                if len(parts) == 3:
                    probs["-".join(parts[:2])] += probability
            probs = dict(probs)
        out[name] = probs or hit.normalized_candidates(method, "market_probability")
    return out


def normalized(values):
    peak = max(values.values(), default=0)
    return {key: value / peak for key, value in values.items()} if peak else {}


def ordered(values):
    return sorted(values, key=lambda key: (-values[key], key))


def historical_x20_all(day, key, x20_summary, independent):
    saved = independent.get("research_ranked_all")
    if isinstance(saved, list) and len(saved) == 30:
        return {
            row["combination"]: float(row["model_probability"])
            for row in saved
            if row.get("combination") and isinstance(row.get("model_probability"), (int, float))
        }
    cutoff = str(x20_summary.get("cutoff") or independent.get("cutoff") or "")
    rev = cutoff[11:16].replace(":", "") if len(cutoff) >= 16 else ""
    if not rev:
        return {}
    source = hit.common.git_json(
        INDEPENDENT_REF,
        f"{day}/x20_predictions/{key}/{rev}/X20_60d_venue_frozen.json",
    ) or {}
    probs = source.get("probabilities", [])
    order = list(permutations(range(6), 3))
    if len(probs) != 120:
        return {}
    pairs = defaultdict(float)
    for row, probability in zip(order, probs):
        if not isinstance(probability, (int, float)) or probability < 0:
            return {}
        pairs[f"{row[0] + 1}-{row[1] + 1}"] += float(probability)
    ranked = ordered(pairs)
    frozen = [
        row.get("combination") for row in independent.get("ranked", [])[:5]
    ]
    if len(pairs) != 30 or frozen and ranked[:5] != frozen:
        return {}
    return dict(pairs)


def source_rows(day, race, x20_by_key):
    out = reconstructed_methods(day, race)
    key = str(race.get("key", ""))
    x20_summary = x20_by_key.get(key, {})
    independent = x20_summary.get("research_exacta_x20", {})
    if isinstance(independent, dict) and not independent.get("retrospective"):
        out["exacta_x20"] = (
            historical_x20_all(day, key, x20_summary, independent)
            or hit.normalized_candidates(independent, "model_probability")
        )
    else:
        out["exacta_x20"] = {}
    return out


def consensus_score(sources, transform="linear"):
    universe = set().union(*(set(values) for values in sources.values()))
    scores = defaultdict(float)
    support = defaultdict(int)
    for values in sources.values():
        norm = normalized(values)
        rows = ordered(values)
        for rank, ticket in enumerate(rows):
            if transform == "sqrt":
                contribution = math.sqrt(norm[ticket])
            elif transform == "borda":
                contribution = 1.0 / math.sqrt(rank + 1)
            elif transform == "top10":
                contribution = (1.0 if rank < 10 else 0.0) + 0.05 / math.sqrt(rank + 1)
            else:
                contribution = norm[ticket]
            scores[ticket] += contribution
            support[ticket] += 1
    return sorted(
        universe,
        key=lambda ticket: (-scores[ticket], -support[ticket], ticket),
    )


def unique_fill(selected, candidates, limit=5):
    out = list(selected)
    for ticket in candidates:
        if ticket not in out:
            out.append(ticket)
            if len(out) == limit:
                break
    return out


def tickets_for(config, sources):
    market = ordered(sources.get("exacta_market", {}))
    marginal = ordered(sources.get("trifecta_market_marginal", {}))
    x20 = ordered(sources.get("exacta_x20", {}))
    linear = consensus_score(sources, "linear")
    if config == "baseline_exacta_market":
        return market[:5]
    if config == "linear_consensus":
        return linear[:5]
    if config == "sqrt_consensus":
        return consensus_score(sources, "sqrt")[:5]
    if config == "borda_consensus":
        return consensus_score(sources, "borda")[:5]
    if config == "top10_vote":
        return consensus_score(sources, "top10")[:5]
    if config == "market3_consensus2":
        return unique_fill(market[:3], linear, 5)
    if config == "marginal3_market2":
        return unique_fill(marginal[:3], market, 5)
    if config == "market4_x20one":
        return unique_fill(market[:4], x20 + linear, 5)
    return []


def row_features(sources):
    return {
        name: ordered(values)
        for name, values in sources.items()
        if values
    }


def learned_tickets(sources, rank_stats):
    universe = set().union(*(set(values) for values in sources.values()))
    scores = defaultdict(float)
    support = defaultdict(int)
    for name, values in sources.items():
        rows = ordered(values)
        for rank, ticket in enumerate(rows):
            stat = rank_stats.get((name, rank), {"n": 0, "hits": 0})
            prior = 1.0 / (rank + 1)
            probability = (stat["hits"] + 10.0 * prior) / (stat["n"] + 10.0)
            scores[ticket] += probability
            support[ticket] += 1
    return sorted(
        universe,
        key=lambda ticket: (-scores[ticket], -support[ticket], ticket),
    )[:5]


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


def fixed_walkforward(days, fixed_daily, warmup_days=3, minimum_settled=100):
    total = blank()
    decisions = []
    for index, day in enumerate(days):
        if index < warmup_days:
            decisions.append({"day": day, "decision": "warmup"})
            continue
        prior = {config: blank() for config in CONFIGS}
        for prior_day in days[:index]:
            for config, row in fixed_daily[prior_day].items():
                add(prior[config], row)
        eligible = [
            (config, row) for config, row in prior.items()
            if row["settled"] >= minimum_settled
        ]
        eligible.sort(
            key=lambda pair: (
                rates(pair[1])["hit_pct"] or -1,
                rates(pair[1])["roi_pct"] or -1,
                pair[0],
            ),
            reverse=True,
        )
        if not eligible:
            decisions.append({"day": day, "decision": "insufficient_history"})
            continue
        config = eligible[0][0]
        result = fixed_daily[day][config]
        add(total, result)
        decisions.append({
            "day": day,
            "decision": "selected",
            "config": config,
            "result": result,
        })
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
    parser.add_argument("--out", default="research/exacta_full30_selector_v1.json")
    args = parser.parse_args()

    races_by_day = {}
    fixed_daily = {}
    reconstruction = defaultdict(int)

    for day in date_range(
        dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    ):
        market = hit.common.git_json(LIVE_REF, f"live/{day}/exacta_latest.json") or {}
        x20 = hit.common.git_json(INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
        x20_by_key = {
            str(row.get("key")): row
            for row in x20.get("races", [])
            if isinstance(row, dict)
        }
        race_rows = []
        daily = {config: blank() for config in CONFIGS}
        for race in market.get("races", []):
            key = str(race.get("key", ""))
            outcome = hit.common.exacta_result(day, key)
            if not outcome:
                continue
            winning, payout = outcome
            sources = source_rows(day, race, x20_by_key)
            if not sources.get("exacta_market"):
                continue
            full_count = len(sources["exacta_market"])
            reconstruction[str(full_count)] += 1
            features = row_features(sources)
            race_rows.append({
                "key": key,
                "winning": winning,
                "payout": payout,
                "sources": sources,
                "features": features,
            })
            for config in CONFIGS:
                add(daily[config], evaluate(tickets_for(config, sources), winning, payout))
        if race_rows:
            races_by_day[day] = race_rows
            fixed_daily[day] = daily

    days = sorted(races_by_day)
    fixed_total = {config: blank() for config in CONFIGS}
    for day in days:
        for config, row in fixed_daily[day].items():
            add(fixed_total[config], row)

    rank_stats = defaultdict(lambda: {"n": 0, "hits": 0})
    learned_total = blank()
    learned_daily = []
    for day_index, day in enumerate(days):
        day_total = blank()
        for race in races_by_day[day]:
            if day_index >= 3:
                tickets = learned_tickets(race["sources"], rank_stats)
                add(day_total, evaluate(tickets, race["winning"], race["payout"]))
            for name, rows in race["features"].items():
                for rank, ticket in enumerate(rows):
                    stat = rank_stats[(name, rank)]
                    stat["n"] += 1
                    stat["hits"] += int(ticket == race["winning"])
        if day_index < 3:
            learned_daily.append({"day": day, "decision": "warmup"})
        else:
            add(learned_total, day_total)
            learned_daily.append({"day": day, "decision": "evaluated", "result": day_total})

    summary = {config: rates(row) for config, row in fixed_total.items()}
    baseline = summary["baseline_exacta_market"]
    candidates = [
        (name, row) for name, row in summary.items()
        if name != "baseline_exacta_market"
    ]
    candidates.sort(
        key=lambda pair: (
            pair[1]["hit_pct"] or -1,
            pair[1]["roi_pct"] or -1,
            pair[0],
        ),
        reverse=True,
    )
    best_name, best = candidates[0]
    hit_lift = best["hit_pct"] - baseline["hit_pct"]
    roi_change = best["roi_pct"] - baseline["roi_pct"]
    learned = rates(learned_total)
    fixed_forward_decisions, fixed_forward_total = fixed_walkforward(days, fixed_daily)
    fixed_forward = rates(fixed_forward_total)
    eligible = (
        best["settled"] >= 1000
        and hit_lift >= 2.0
        and roi_change >= -3.0
        and learned["settled"] >= 500
        and learned["hit_pct"] is not None
        and learned["hit_pct"] >= baseline["hit_pct"]
        and fixed_forward["settled"] >= 500
        and fixed_forward["hit_pct"] is not None
        and fixed_forward["hit_pct"] >= baseline["hit_pct"]
    )
    last_day = days[-1] if days else None
    last_day_details = []
    if last_day:
        for race in races_by_day[last_day]:
            tickets = tickets_for("marginal3_market2", race["sources"])
            last_day_details.append({
                "key": race["key"],
                "tickets": tickets,
                "winning": race["winning"],
                "hit": race["winning"] in tickets,
                "payout": race["payout"],
            })

    report = {
        "policy": "exacta-full30-hit-selector-v1",
        "research_only": True,
        "production_changed": False,
        "objective": "select five from reconstructed frozen 30-way books",
        "date_range": [args.start, args.end],
        "available_days": days,
        "last_day_details": last_day_details,
        "reconstruction_candidate_count": dict(sorted(reconstruction.items())),
        "fixed_results": summary,
        "fixed_daily": {
            day: {config: rates(row) for config, row in rows.items()}
            for day, rows in fixed_daily.items()
        },
        "fixed_config_walkforward": {
            "decisions": fixed_forward_decisions,
            "total": fixed_forward,
        },
        "best_fixed": {
            "config": best_name,
            "result": best,
            "hit_lift_pp": round(hit_lift, 2),
            "roi_change_pp": round(roi_change, 2),
        },
        "learned_rank_forward": {
            "daily": learned_daily,
            "total": learned,
        },
        "adoption_gate": {
            "minimum_settled": 1000,
            "minimum_hit_lift_pp": 2.0,
            "maximum_roi_loss_pp": 3.0,
            "minimum_learned_forward_settled": 500,
            "minimum_fixed_forward_settled": 500,
            "eligible": eligible,
            "decision": "manual_review_required" if eligible else "research_continue",
        },
        "limitations": [
            "X20 currently contributes its frozen top five; market sources contribute up to all 30 pairs.",
            "Historical full books are reconstructed only from saved pre-cutoff snapshots.",
            "The learned selector updates rank statistics after each complete day.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "days": len(days),
        "best": report["best_fixed"],
        "learned": learned,
        "fixed_forward": fixed_forward,
        "gate": report["adoption_gate"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
