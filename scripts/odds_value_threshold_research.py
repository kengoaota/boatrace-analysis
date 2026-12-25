#!/usr/bin/env python3
"""Research-only replay for odds-value threshold selection.

This file intentionally reads boatrace-live snapshots and writes only a
research report. It does not modify production forecasts, site data, or
purchase gates.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

THRESHOLDS = (1.00, 1.05, 1.10, 1.15, 1.20, 1.25)
CAPS = (1, 3, 5)
METHODS = ("previous", "current", "new", "quant_fixed", "quant_weekly")


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        value = json.load(fh)
    if not isinstance(value, dict):
        raise ValueError(f"object required: {path}")
    return value


def stamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def settled_outcomes(backtest: dict[str, Any]) -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for row in backtest.get("races", []):
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        combination = row.get("combination")
        if not isinstance(key, str) or not isinstance(combination, str):
            continue
        item = {
            "revenue": float(row.get("revenue") or 0),
            "refund": float(row.get("refund") or 0),
            "hit": float(row.get("hit") or 0),
        }
        old = out.get((key, combination))
        if old is None or item["revenue"] > old["revenue"]:
            out[(key, combination)] = item
    return out


def candidate_rows(latest: dict[str, Any], outcomes: dict[tuple[str, str], dict[str, float]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for race in latest.get("races", []):
        if not isinstance(race, dict):
            continue
        key = race.get("key")
        cutoff = stamp(race.get("cutoff"))
        if not isinstance(key, str) or cutoff is None:
            continue
        by_combination: dict[str, dict[str, Any]] = {}
        methods = race.get("methods") or {}
        for method in METHODS:
            row = methods.get(method)
            if not isinstance(row, dict):
                continue
            combination = row.get("combination")
            odds = row.get("observed_odds")
            expected = row.get("expected_return")
            if not isinstance(combination, str):
                continue
            try:
                odds = float(odds)
                expected = float(expected)
            except (TypeError, ValueError):
                continue
            calculated_at = stamp(row.get("calculated_at") or row.get("source_at"))
            if calculated_at is not None and calculated_at >= cutoff:
                continue
            outcome = outcomes.get((key, combination))
            if outcome is None:
                continue
            item = {
                "combination": combination,
                "method": method,
                "odds": odds,
                "expected_return": expected,
                "outcome": outcome,
            }
            old = by_combination.get(combination)
            if old is None or item["expected_return"] > old["expected_return"]:
                by_combination[combination] = item
        if by_combination:
            out.append({"key": key, "cutoff": race.get("cutoff"), "candidates": list(by_combination.values())})
    return out


def select(rows: list[dict[str, Any]], threshold: float, cap: int) -> list[dict[str, Any]]:
    selected = [row for row in rows if row["expected_return"] >= threshold]
    selected.sort(key=lambda row: (-row["expected_return"], row["combination"]))
    return selected[:cap]


def evaluate(races: list[dict[str, Any]], threshold: float, cap: int) -> dict[str, Any]:
    races_used = points = hits = 0
    stake = revenue = refunds = 0.0
    by_band: dict[str, dict[str, float]] = {}
    for race in races:
        picks = select(race["candidates"], threshold, cap)
        if not picks:
            continue
        races_used += 1
        points += len(picks)
        stake += 100 * len(picks)
        for pick in picks:
            outcome = pick["outcome"]
            hits += int(outcome["hit"])
            revenue += outcome["revenue"]
            refunds += outcome["refund"]
            odds = pick["odds"]
            band = "lt20" if odds < 20 else "20_50" if odds < 50 else "50_100" if odds < 100 else "100_plus"
            item = by_band.setdefault(band, {"points": 0, "hits": 0, "revenue": 0.0, "refunds": 0.0})
            item["points"] += 1
            item["hits"] += int(outcome["hit"])
            item["revenue"] += outcome["revenue"]
            item["refunds"] += outcome["refund"]
    return {
        "threshold": threshold,
        "cap": cap,
        "races": races_used,
        "coverage_pct": round(100 * races_used / len(races), 4) if races else 0,
        "points": points,
        "hits": hits,
        "hit_pct": round(100 * hits / races_used, 4) if races_used else 0,
        "stake": round(stake, 2),
        "revenue": round(revenue, 2),
        "refunds": round(refunds, 2),
        "roi_pct": round(100 * (revenue + refunds) / stake, 4) if stake else None,
        "profit": round(revenue + refunds - stake, 2),
        "by_band": by_band,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-root", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dates = sorted(
        path.name for path in args.live_root.iterdir()
        if path.is_dir() and args.start <= path.name <= args.end
    )
    races: list[dict[str, Any]] = []
    for date in dates:
        latest_path = args.live_root / date / "trifecta_latest.json"
        backtest_path = args.live_root / date / "trifecta_backtest_day.json"
        if not latest_path.exists() or not backtest_path.exists():
            continue
        races.extend(candidate_rows(read_json(latest_path), settled_outcomes(read_json(backtest_path))))

    report = {
        "schema": "odds-value-threshold-research-v1",
        "research_only": True,
        "production_eligible": False,
        "start": args.start,
        "end": args.end,
        "source_dates": dates,
        "evaluated_races": len(races),
        "results": [evaluate(races, threshold, cap) for threshold in THRESHOLDS for cap in CAPS],
        "policy_note": "No production forecast, site display, or purchase gate is changed.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
