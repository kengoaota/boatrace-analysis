#!/usr/bin/env python3
"""Merge saved prospective G forecasts into the lightweight today view.

The live monitor writes the authoritative per-race G files first.  This small
post-step keeps the historical/today panel in sync without recalculating a
forecast or using any post-cutoff input.
"""
from __future__ import annotations

import itertools
import json
import sys
from datetime import datetime
from pathlib import Path


ORDERS = list(itertools.permutations(range(1, 7), 3))


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}


def write_if_changed(path: Path, payload: dict) -> bool:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    try:
        if path.read_text(encoding="utf-8") == text:
            return False
    except (FileNotFoundError, OSError):
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return True


def ranked_from_probabilities(values: object) -> list[int]:
    if isinstance(values, dict):
        try:
            return [int(boat) for boat, _ in sorted(
                ((int(boat), float(probability)) for boat, probability in values.items()),
                key=lambda item: (-item[1], item[0])
            )[:3]]
        except (TypeError, ValueError):
            return []
    if not isinstance(values, list) or len(values) != len(ORDERS):
        return []
    marginal = [0.0] * 6
    try:
        for order, probability in zip(ORDERS, values):
            marginal[order[2] - 1] += float(probability)
    except (TypeError, ValueError):
        return []
    return sorted(range(1, 7), key=lambda boat: (-marginal[boat - 1], boat))[:3]


def ranked_from_source(source: dict) -> list[int]:
    saved = source.get("roi_ranked_boats") or source.get("ranked_boats")
    if isinstance(saved, list):
        try:
            ranked = [int(boat) for boat in saved if 1 <= int(boat) <= 6]
            if len(ranked) >= 1:
                return list(dict.fromkeys(ranked))[:3]
        except (TypeError, ValueError):
            pass
    return ranked_from_probabilities(source.get("probabilities"))


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    day_dirs = sorted(p for p in root.glob("20??-??-??") if (p / "latest.json").is_file())
    if not day_dirs:
        return 0
    day_root = day_dirs[-1]
    latest = read(day_root / "latest.json")
    if not latest.get("date") or not isinstance(latest.get("races"), list):
        return 0
    target = day_root / "third_place_independent_today.json"
    existing = read(target)
    races = existing.get("races") if isinstance(existing.get("races"), list) else []
    by_key = {str(row.get("key")): row for row in races if isinstance(row, dict) and row.get("key")}
    added = 0
    for race in latest["races"]:
        if not isinstance(race, dict):
            continue
        g = race.get("methods", {}).get("G_independent_positions")
        if not isinstance(g, dict) or g.get("status") != "saved":
            continue
        key = str(race.get("key", ""))
        cutoff = g.get("cutoff") or race.get("cutoff")
        calculated = g.get("calculated_at")
        try:
            if datetime.fromisoformat(str(calculated)) >= datetime.fromisoformat(str(cutoff)):
                continue
        except (TypeError, ValueError):
            continue
        if key in by_key:
            continue
        revision = str(cutoff)[11:16].replace(":", "")
        source = read(day_root / "predictions" / key / revision / "G_independent_positions.json")
        ranked = ranked_from_source(source)
        if len(ranked) != 2:
            continue
        row = {
            "key": key,
            "venue": key[:2],
            "race": int(key[3:]),
            "cutoff": cutoff,
            "ranked_boats": ranked,
            "roi_ranked_boats": source.get("roi_ranked_boats", ranked),
            "probability_ranked_boats": source.get("probability_ranked_boats"),
            "candidate": source.get("candidate"),
            "decision": source.get("decision", "watch"),
            "status": "saved",
            "model": "G_independent_positions",
            "source": "research-independent-live",
            "calculated_at": calculated,
            "entry_fetched_at": g.get("entry_fetched_at"),
            "exhibition_fetched_at": g.get("exhibition_fetched_at"),
            "virtual_only": True,
        }
        for name in ("forecast_mode", "selection_mode", "value_scores", "payout_proxy", "target_band_proxy", "inputs"):
            if source.get(name) is not None:
                row[name] = source[name]
        by_key[key] = row
        added += 1
    if not added:
        return 0
    merged = sorted(by_key.values(), key=lambda row: (str(row.get("cutoff", "")), str(row.get("key", ""))))
    payload = dict(existing)
    payload["date"] = latest["date"]
    payload["generated_at"] = datetime.now().astimezone().isoformat()
    payload["source"] = "research-independent-live/latest.json + saved third-place backfill"
    payload["races"] = merged
    if write_if_changed(target, payload):
        print("updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
