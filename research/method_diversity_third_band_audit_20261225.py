#!/usr/bin/env python3
"""Research-only audit for genuinely independent five-way forecasts.

The audit does not alter production predictions. It measures whether the five
saved methods are actually different and tests a pre-declared third-place
candidate cap by payout band. Missing odds/features are reported, never
imputed.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

METHODS = ("previous", "current", "new", "quant_fixed", "quant_weekly")
BANDS = ((0.0, 10.0, 1), (10.0, 30.0, 2), (30.0, 80.0, 3), (80.0, float("inf"), 4))


def load(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def combo(row):
    if isinstance(row, str):
        return row.replace("-", "")
    if isinstance(row, dict):
        for key in ("combination", "ticket", "combo", "prediction"):
            value = row.get(key)
            if value:
                return str(value).replace("-", "")
    return None


def odds(row):
    if isinstance(row, dict):
        for key in ("odds", "observed_odds", "payout_odds", "quote"):
            value = row.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
    return None


def cap_for_odds(value):
    if value is None:
        return None
    for low, high, cap in BANDS:
        if low < value <= high:
            return cap
    return None


def method_rows(path):
    obj = load(path, {})
    methods = obj.get("methods") if isinstance(obj, dict) else {}
    if not isinstance(methods, dict):
        return {}
    result = {}
    for method in METHODS:
        item = methods.get(method)
        if not isinstance(item, dict):
            continue
        value = item.get("combination") or item.get("tickets") or item.get("ranked")
        if isinstance(value, list):
            values = [combo(x) for x in value]
        else:
            values = [combo(value)]
        result[method] = [x for x in values if x]
    return result


def audit_diversity(root, dates):
    races = 0
    overlap = Counter()
    unique = Counter()
    method_presence = Counter()
    examples = []
    for date in dates:
        path = root / date / "trifecta_latest.json"
        obj = load(path)
        if not isinstance(obj, dict):
            continue
        for race in obj.get("races") or []:
            if not isinstance(race, dict):
                continue
            methods = method_rows({"__inline__": race}) if False else method_rows_from_race(race)
            if not methods:
                continue
            races += 1
            for method in methods:
                method_presence[method] += 1
            keys = list(methods)
            for left, right in itertools.combinations(keys, 2):
                overlap[f"{left}:{right}"] += len(set(methods[left]) & set(methods[right]))
            union = set().union(*(set(v) for v in methods.values()))
            for method, values in methods.items():
                unique[method] += len(set(values) - (union - set(values)))
            if len(examples) < 10 and len({tuple(v) for v in methods.values()}) == 1:
                examples.append({"date": date, "key": race.get("key"), "methods": methods})
    return {
        "races_with_saved_methods": races,
        "method_presence": dict(method_presence),
        "pairwise_shared_ticket_count": dict(overlap),
        "method_unique_ticket_count": dict(unique),
        "identical_method_examples": examples,
        "interpretation": {
            "independent_if": "pairwise overlap falls materially and each method has method-specific unique tickets",
            "current_failure_signal": "all five method lists identical or nearly identical",
        },
    }


def method_rows_from_race(race):
    methods = race.get("methods")
    if not isinstance(methods, dict):
        return {}
    result = {}
    for method in METHODS:
        item = methods.get(method)
        if not isinstance(item, dict):
            continue
        values = item.get("ranked") or item.get("tickets") or item.get("combination")
        if isinstance(values, list):
            values = [combo(x) for x in values]
        else:
            values = [combo(values)]
        result[method] = [x for x in values if x]
    return result


def audit_third_caps(root, dates):
    counts = Counter()
    missing_odds = 0
    available = 0
    examples = []
    names = ("third_place_independent_latest.json", "third_place_latest.json",
             "third_exacta_latest.json", "third_place_predictions.json")
    for date in dates:
        path = next((root / date / name for name in names
                     if (root / date / name).exists()), None)
        obj = load(path) if path else None
        rows = obj.get("races") if isinstance(obj, dict) else None
        if not isinstance(rows, list):
            continue
        for race in rows:
            if not isinstance(race, dict):
                continue
            candidates = race.get("candidates") or race.get("ranked_boats") or race.get("predictions")
            if not isinstance(candidates, list) or not candidates:
                continue
            available += 1
            first_odds = next((odds(x) for x in candidates if odds(x) is not None), None)
            cap = cap_for_odds(first_odds)
            if cap is None:
                missing_odds += 1
                continue
            counts[str(cap)] += 1
            if len(examples) < 10:
                examples.append({"date": date, "key": race.get("key"),
                                 "first_candidate_odds": first_odds,
                                 "candidate_count": len(candidates),
                                 "band_cap": cap})
    return {
        "races_with_third_candidates": available,
        "band_cap_distribution": dict(counts),
        "missing_band_odds": missing_odds,
        "policy": {
            "up_to_10x": 1,
            "over_10x_to_30x": 2,
            "over_30x_to_80x": 3,
            "over_80x": 4,
            "adaptive_rule": "cap is an upper limit; retain fewer when probability gap or EV gate fails",
        },
        "examples": examples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--start", default="2026-12-01")
    ap.add_argument("--end", default="2026-12-25")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    dates = sorted(p.name for p in args.root.iterdir()
                   if p.is_dir() and args.start <= p.name <= args.end)
    report = {
        "status": "research_only",
        "date_range": [args.start, args.end],
        "five_way_diversity": audit_diversity(args.root, dates),
        "third_place_variable_caps": audit_third_caps(args.root, dates),
        "production_change": False,
        "next_step": "Run feature-separated generators and evaluate on an untouched forward block.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
