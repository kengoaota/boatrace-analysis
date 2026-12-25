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

def evaluate(
    days: dict[str, dict],
    selected_days: list[str],
    allocation: tuple[int, int, int],
) -> dict:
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
            actual = str(actual_rows[0]['actual']).strip()
            picks: list[tuple[str, str, dict]] = []
            seen: set[str] = set()
            for band, count in zip(BANDS, allocation):
                row = rows.get(band)
                if row is None:
                    continue
                for ticket in row['tickets'][:count]:
                    ticket = str(ticket).strip()
                    if ticket in seen:
                        duplicate_removed += 1
                        continue
                    seen.add(ticket)
                    picks.append((ticket, band, row))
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
                returns = [
                    float(row.get("paid", 0) or 0) + float(row.get("refund", 0) or 0)
                    for _, row in matches
                ]
                paid = max(returns)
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
        "allocation": list(allocation),
        "races": races,
        "bets": bets,
        "hits": hits,
        "hit_rate_pct": round(100 * hits / races, 3) if races else None,
        "stake_yen": stake,
        "payout_yen": round(payout, 2),
        "net_yen": round(payout - stake, 2),
        "roi_pct": round(100 * payout / stake, 3) if stake else None,
        "duplicate_removed": duplicate_removed,
        "band_hits": dict(band_hits),
        "band_payout_yen": {k: round(v, 2) for k, v in band_payout.items()},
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


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    days = load_days(root, args.start, args.end)
    validate_days(days)

    train_days = sorted(day for day in days if day < args.holdout_start)
    holdout_days = sorted(day for day in days if day >= args.holdout_start)
    if not train_days or not holdout_days:
        raise ValueError("both training and holdout days are required")

    configs = allocations()
    train_trials = []
    for allocation in configs:
        train_trials.append(evaluate(days, train_days, allocation))
    selected = max(train_trials, key=score_train)
    selected_allocation = tuple(selected["allocation"])

    report = {
        "schema": "x20-five-point-band-optimizer-v2",
        "research_only": True,
        "production_eligible": False,
        "data_source": "x20_forward_daily_v1.json",
        "training_days": train_days,
        "holdout_days": holdout_days,
        "allocation_search": [
            {
                "allocation": row["allocation"],
                "roi_pct": row["roi_pct"],
                "hit_rate_pct": row["hit_rate_pct"],
                "net_yen": row["net_yen"],
                "bets": row["bets"],
                "duplicate_removed": row["duplicate_removed"],
            }
            for row in train_trials
        ],
        "selected_by_training_only": list(selected_allocation),
        "baseline_221_train": evaluate(days, train_days, (2, 2, 1)),
        "selected_train": selected,
        "baseline_221_holdout": evaluate(days, holdout_days, (2, 2, 1)),
        "selected_holdout": evaluate(days, holdout_days, selected_allocation),
        "baseline_221_all": evaluate(days, sorted(days), (2, 2, 1)),
        "selected_all": evaluate(days, sorted(days), selected_allocation),
        "caveats": [
            "No production logic, display, or collection path is changed.",
            "The holdout is evaluated after selecting only from training days.",
            "No synthetic races, odds, payouts, or missing rows are created.",
            "A high result dependent on a single payout is not production-eligible.",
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
        "baseline_221_holdout": report["baseline_221_holdout"],
        "selected_holdout": report["selected_holdout"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
