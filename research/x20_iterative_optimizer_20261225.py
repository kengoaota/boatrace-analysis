#!/usr/bin/env python3
"""Research-only x20 five-point band optimizer.

This script reads settled x20_forward_daily_v1.json files already present in
the research branch. It never writes production files and never creates
synthetic races or payouts.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

BANDS = ("20_50", "50_100", "100_plus")
DEFAULT_START = "2026-12-14"
DEFAULT_HOLDOUT_START = "2026-12-22"
DEFAULT_END = "2026-12-24"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--holdout-start", default=DEFAULT_HOLDOUT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument(
        "--output",
        default="research/results/x20_iterative_20261225.json",
    )
    return parser.parse_args()


def load_days(root: Path, start: str, end: str) -> dict[str, dict]:
    date.fromisoformat(start)
    date.fromisoformat(end)
    days: dict[str, dict] = {}
    for path in sorted(root.glob("????-??-??/x20_forward_daily_v1.json")):
        day = path.parent.name
        if not start <= day <= end:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("research_only") is not True:
            raise ValueError(f"{path}: research_only=true is required")
        if payload.get("production_eligible") is not False:
            raise ValueError(f"{path}: production_eligible=false is required")
        for band in BANDS:
            rows = payload.get("methods", {}).get(band, {}).get("races")
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"{path}: missing settled rows for {band}")
        days[day] = payload
    if not days:
        raise ValueError(f"no x20_forward_daily_v1.json in {start}..{end}")
    return days


def validate_days(days: dict[str, dict]) -> None:
    for day, payload in days.items():
        maps = {}
        all_keys = set()
        for band in BANDS:
            rows = payload['methods'][band]['races']
            band_map = {}
            for row in rows:
                key = str(row.get('key') or '').strip()
                if not key or key in band_map:
                    raise ValueError(f'{day}: duplicate or empty race key in {band}')
                band_map[key] = row
                all_keys.add(key)
            maps[band] = band_map
        for key in sorted(all_keys):
            actuals = {
                str(maps[band][key].get('actual') or '').strip()
                for band in BANDS if key in maps[band]
            }
            if len(actuals) != 1:
                raise ValueError(f'{day}/{key}: actual result mismatch or missing')
            actual = next(iter(actuals))
            if len(actual) not in (2, 3) or not actual.isdigit():
                raise ValueError(f'{day}/{key}: invalid actual')
            for band, band_map in maps.items():
                row = band_map.get(key)
                if row is None:
                    continue
                tickets = [str(x).strip() for x in row.get('tickets', [])]
                if not tickets:
                    raise ValueError(f'{day}/{key}: empty tickets')
                if any(len(ticket) not in (2, 3) or not ticket.isdigit() for ticket in tickets):
                    raise ValueError(f'{day}/{key}: invalid ticket')
                if not isinstance(row.get('paid', 0), (int, float)):
                    raise ValueError(f'{day}/{key}: invalid paid')
                if not isinstance(row.get('refund', 0), (int, float)):
                    raise ValueError(f'{day}/{key}: invalid refund')

def allocations(total: int = 5, max_per_band: int = 2) -> list[tuple[int, int, int]]:
    return [
        combo
        for combo in itertools.product(range(max_per_band + 1), repeat=3)
        if sum(combo) == total
    ]


def race_maps(payload: dict) -> dict[str, dict[str, dict]]:
    return {
        band: {
            str(row['key']).strip(): row
            for row in payload['methods'][band]['races']
        }
        for band in BANDS
    }

def candidate_positions(rows: dict[str, dict | None]) -> list[tuple[str, str, dict]]:
    positions = []
    for band in BANDS:
        row = rows.get(band)
        if row is None:
            continue
        for rank, ticket in enumerate(row.get("tickets", [])[:2]):
            positions.append((f"{band}:{rank}", str(ticket).strip(), band))
    return positions


def race_features(rows: dict[str, dict | None]) -> dict[str, int]:
    positions = candidate_positions(rows)
    counts = defaultdict(int)
    first = defaultdict(int)
    for position, ticket, band in positions:
        counts[ticket] += 1
        if position.endswith(":0"):
            first[ticket] += 1
    return {
        "unique_count": len(counts),
        "max_overlap": max(counts.values(), default=0),
        "first_agreement": max(first.values(), default=0),
    }


def choose_positions(rows: dict[str, dict | None], spec: dict) -> list[tuple[str, str, dict]]:
    positions = candidate_positions(rows)
    lookup = {key: (ticket, band) for key, ticket, band in positions}

    if spec["type"] == "mask":
        omitted = spec["omitted"]
    elif spec["type"] == "dynamic":
        feature = race_features(rows)[spec["feature"]]
        omitted = spec["low_omitted"] if feature <= spec["threshold"] else spec["high_omitted"]
    elif spec["type"] == "skip":
        feature = race_features(rows)[spec["feature"]]
        skip = feature <= spec["threshold"] if spec["when"] == "le" else feature >= spec["threshold"]
        if skip:
            return []
        omitted = spec["omitted"]
    else:
        raise ValueError(f"unknown strategy type: {spec['type']}")

    picks = []
    seen = set()
    for key, ticket, band in positions:
        if key == omitted:
            continue
        if ticket in seen:
            continue
        seen.add(ticket)
        picks.append((ticket, band, rows[band]))
    return picks


def strategy_specs() -> list[dict]:
    slots = [f"{band}:{rank}" for band in BANDS for rank in range(2)]
    specs = [
        {
            "name": "mask_omit_" + omitted.replace(":", "_"),
            "type": "mask",
            "omitted": omitted,
        }
        for omitted in slots
    ]
    features = {
        "unique_count": (3, 4, 5),
        "max_overlap": (1, 2),
        "first_agreement": (1, 2),
    }
    for feature, thresholds in features.items():
        for low, high in itertools.permutations(slots, 2):
            for threshold in thresholds:
                specs.append({
                    "name": f"dynamic_{feature}_{threshold}_{low.replace(':', '_')}_"
                            f"{high.replace(':', '_')}",
                    "type": "dynamic",
                    "feature": feature,
                    "threshold": threshold,
                    "low_omitted": low,
                    "high_omitted": high,
                })
        for omitted in slots:
            for threshold in thresholds:
                for when in ("le", "ge"):
                    specs.append({
                        "name": f"skip_{feature}_{when}_{threshold}_"
                                f"{omitted.replace(':', '_')}",
                        "type": "skip",
                        "feature": feature,
                        "threshold": threshold,
                        "when": when,
                        "omitted": omitted,
                    })
    return specs


def evaluate(days: dict[str, dict], selected_days: list[str], spec: dict) -> dict:
    races = bets = hits = payout = duplicate_removed = 0
    daily = {}
    band_hits = defaultdict(int)
    band_payout = defaultdict(float)

    for day in selected_days:
        payload = days[day]
        maps = race_maps(payload)
        keys = sorted(set().union(*(set(maps[band]) for band in BANDS)))
        day_races = day_bets = day_hits = day_payout = 0
        for key in keys:
            rows = {band: maps[band].get(key) for band in BANDS}
            actual_rows = [row for row in rows.values() if row is not None]
            if not actual_rows:
                continue
            actual = str(actual_rows[0]["actual"]).strip()
            all_positions = candidate_positions(rows)
            raw_count = len(all_positions)
            picks = choose_positions(rows, spec)
            duplicate_removed += raw_count - len(set(ticket for _, ticket, _ in all_positions))
            if not picks:
                continue
            races += 1
            bets += len(picks)
            day_races += 1
            day_bets += len(picks)
            matches = [(band, row) for ticket, band, row in picks if ticket == actual]
            if matches:
                hits += 1
                day_hits += 1
                paid = max(
                    float(row.get("paid", 0) or 0) +
                    float(row.get("refund", 0) or 0)
                    for _, row in matches
                )
                payout += paid
                day_payout += paid
                band = matches[0][0]
                band_hits[band] += 1
                band_payout[band] += paid
        daily[day] = {
            "races": day_races,
            "bets": day_bets,
            "hits": day_hits,
            "payout_yen": round(day_payout, 2),
            "stake_yen": day_bets * 100,
            "roi_pct": round(100 * day_payout / (day_bets * 100), 3)
            if day_bets else None,
        }

    stake = bets * 100
    return {
        "strategy": spec,
        "races": races,
        "bets": bets,
        "hits": hits,
        "hit_rate_pct": round(100 * hits / races, 3) if races else None,
        "stake_yen": stake,
        "payout_yen": round(payout, 2),
        "net_yen": round(payout - stake, 2),
        "roi_pct": round(100 * payout / stake, 3) if stake else None,
        "coverage_pct": round(100 * races / sum(
            len(days[day]["methods"][BANDS[0]]["races"]) for day in selected_days
        ), 3) if selected_days else None,
        "duplicate_removed": duplicate_removed,
        "band_hits": dict(band_hits),
        "band_payout_yen": {key: round(value, 2) for key, value in band_payout.items()},
        "daily": daily,
    }


def score_train(result: dict) -> tuple:
    daily_roi = [
        row["roi_pct"] for row in result["daily"].values()
        if row["roi_pct"] is not None
    ]
    profitable_days = sum(roi >= 100 for roi in daily_roi)
    median_roi = sorted(daily_roi)[len(daily_roi) // 2] if daily_roi else -1
    return (
        profitable_days,
        median_roi,
        result["roi_pct"] if result["roi_pct"] is not None else -1,
        result["hits"],
    )


def compact(result: dict) -> dict:
    return {
        "strategy": result["strategy"],
        "roi_pct": result["roi_pct"],
        "hit_rate_pct": result["hit_rate_pct"],
        "net_yen": result["net_yen"],
        "bets": result["bets"],
        "coverage_pct": result["coverage_pct"],
        "duplicate_removed": result["duplicate_removed"],
    }


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    days = load_days(root, args.start, args.end)
    validate_days(days)

    train_days = sorted(day for day in days if day < args.holdout_start)
    holdout_days = sorted(day for day in days if day >= args.holdout_start)
    if not train_days or not holdout_days:
        raise ValueError("both training and holdout days are required")

    specs = strategy_specs()
    train_trials = [evaluate(days, train_days, spec) for spec in specs]
    minimum_races = max(20, int(0.15 * sum(
        len(days[day]["methods"][BANDS[0]]["races"]) for day in train_days
    )))
    valid = [row for row in train_trials if row["races"] >= minimum_races]
    if not valid:
        raise ValueError("no research strategy met the minimum coverage")
    selected = max(valid, key=score_train)
    selected_spec = selected["strategy"]

    baseline_spec = {
        "name": "baseline_221",
        "type": "mask",
        "omitted": "100_plus:1",
    }
    baseline_train = evaluate(days, train_days, baseline_spec)
    baseline_holdout = evaluate(days, holdout_days, baseline_spec)
    selected_holdout = evaluate(days, holdout_days, selected_spec)

    report = {
        "schema": "x20-five-point-band-optimizer-v3",
        "research_only": True,
        "production_eligible": False,
        "data_source": "x20_forward_daily_v1.json",
        "training_days": train_days,
        "holdout_days": holdout_days,
        "strategy_count": len(specs),
        "minimum_training_races": minimum_races,
        "selected_by_training_only": selected_spec,
        "baseline_221_train": baseline_train,
        "selected_train": selected,
        "baseline_221_holdout": baseline_holdout,
        "selected_holdout": selected_holdout,
        "baseline_221_all": evaluate(days, sorted(days), baseline_spec),
        "selected_all": evaluate(days, sorted(days), selected_spec),
        "top20_train": [
            compact(row) for row in sorted(
                valid, key=score_train, reverse=True
            )[:20]
        ],
        "caveats": [
            "No production logic, display, or collection path is changed.",
            "The holdout is evaluated after selecting only from training days.",
            "No synthetic races, odds, payouts, or missing rows are created.",
            "Dynamic and skip strategies are research candidates, not production rules.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "selected_by_training_only": report["selected_by_training_only"],
        "baseline_221_holdout": compact(report["baseline_221_holdout"]),
        "selected_holdout": compact(report["selected_holdout"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
