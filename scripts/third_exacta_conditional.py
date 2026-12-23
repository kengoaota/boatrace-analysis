"""Research conditional exacta selector linked to independent third-place predictions.

Research only. It preserves five tickets and replaces contradictory baseline tickets
only when the third-place top-two confidence is high enough and a full-30
alternative has sufficient market probability.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import unicodedata
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

BASE_REF = "origin/boatrace-live"
THIRD_REF = "origin/research-independent-live"
METHODS = ("exacta_market_15m", "exacta_market")
THRESHOLDS = (0.00, 0.35, 0.40, 0.45, 0.50)
RELATIVE_MIN = 0.55
STAKE = 500


def git_json(ref: str, path: str):
    try:
        raw = subprocess.check_output(
            ["git", "show", f"{ref}:{path}"], text=True, stderr=subprocess.DEVNULL
        )
        return json.loads(raw)
    except (subprocess.CalledProcessError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def days(start: str, end: str):
    a = dt.date.fromisoformat(start)
    b = dt.date.fromisoformat(end)
    return [(a + dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def digits(value):
    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"[^0-9]", "", normalized)


def parse_result(raw):
    if not isinstance(raw, dict) or raw.get("status") != "confirmed":
        return None
    finish = {}
    exacta = None
    third = None
    payout = 0
    for table in raw.get("tables", []):
        if not table:
            continue
        header = [str(x).strip() for x in table[0]]
        if header[:2] == ["着", "枠"]:
            for row in table[1:]:
                if len(row) >= 2:
                    place = digits(row[0])
                    lane = digits(row[1])
                    if place in {"1", "2", "3"} and lane in {"1", "2", "3", "4", "5", "6"}:
                        finish[int(place)] = int(lane)
        if header[:2] == ["勝式", "組番"]:
            for row in table[1:]:
                if len(row) < 3:
                    continue
                market = str(row[0]).strip()
                if market == "2連単":
                    pair = re.findall(r"[1-6]", str(row[1]))
                    if len(pair) >= 2:
                        exacta = f"{pair[0]}-{pair[1]}"
                    amount = digits(row[2])
                    if amount:
                        payout = int(amount)
    if exacta is None and 1 in finish and 2 in finish:
        exacta = f"{finish[1]}-{finish[2]}"
    third = finish.get(3)
    if exacta is None or third is None:
        return None
    return exacta, third, payout


def normalize_pair(value):
    pair = re.findall(r"[1-6]", str(value or ""))
    return f"{pair[0]}-{pair[1]}" if len(pair) >= 2 and pair[0] != pair[1] else None


def rows_to_values(method):
    rows = method.get("research_ranked_all") or method.get("ranked") or []
    out = {}
    for rank, row in enumerate(rows):
        pair = normalize_pair(row.get("combination"))
        if not pair:
            continue
        probability = row.get("market_probability")
        if not isinstance(probability, (int, float)):
            probability = 1.0 / (rank + 1)
        out[pair] = {
            "probability": float(probability),
            "odds": row.get("odds"),
            "rank": rank,
        }
    return out


def select_conditional(base, full, third_boats, confidence, threshold):
    if threshold and confidence < threshold:
        return list(base), 0, []
    third_set = set(third_boats)
    conflicting = [pair for pair in base if any(int(x) in third_set for x in pair.split("-"))]
    if not conflicting:
        return list(base), 0, []
    min_conflict = min(full.get(pair, {}).get("probability", 0.0) for pair in conflicting)
    candidates = [
        pair for pair, row in full.items()
        if pair not in base
        and not any(int(x) in third_set for x in pair.split("-"))
        and row.get("probability", 0.0) >= min_conflict * RELATIVE_MIN
    ]
    candidates.sort(key=lambda pair: (-full[pair].get("probability", 0.0), full[pair].get("rank", 999), pair))
    selected = list(base)
    replacements = []
    for old, new in zip(conflicting, candidates):
        selected[selected.index(old)] = new
        replacements.append({"from": old, "to": new})
    return selected, len(replacements), replacements


def blank():
    return {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}


def add(a, b):
    for key in blank():
        a[key] += b.get(key, 0)


def evaluate(picks, outcome):
    row = blank()
    if not outcome or len(picks) != 5:
        return row
    winning, _, payout = outcome
    row["settled"] = 1
    row["stake"] = STAKE
    if winning in picks:
        row["hits"] = 1
        row["revenue"] = payout
    return row


def rates(row):
    settled = row["settled"]
    return {
        **row,
        "hit_pct": round(100 * row["hits"] / settled, 2) if settled else None,
        "roi_pct": round(100 * row["revenue"] / row["stake"], 2) if row["stake"] else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default="2026-12-23")
    parser.add_argument("--out", default="research/third_exacta_conditional_v1.json")
    args = parser.parse_args()

    totals = {"baseline": blank(), **{f"conditional_{t:.2f}": blank() for t in THRESHOLDS}}
    high = {name: blank() for name in totals}
    daily = defaultdict(lambda: {"baseline": blank(), **{f"conditional_{t:.2f}": blank() for t in THRESHOLDS}})
    diagnostics = Counter()
    examples = []

    for day in days(args.start, args.end):
        exacta_day = git_json(BASE_REF, f"live/{day}/exacta_latest.json") or {}
        third_day = git_json(THIRD_REF, f"historical/third_place_{day}.json") or {}
        third_by_key = {str(x.get("venue", "")).zfill(2) + "-" + str(x.get("race", "")).zfill(2): x
                        for x in third_day.get("races", []) if isinstance(x, dict)}
        for race in exacta_day.get("races", []):
            key = str(race.get("key", ""))
            raw_result = git_json(BASE_REF, f"live/{day}/results/{key}.json")
            outcome = parse_result(raw_result)
            third = third_by_key.get(key)
            if not outcome or not third:
                continue
            ranked_boats = [int(x) for x in third.get("ranked_boats") or [] if str(x).isdigit() and 1 <= int(x) <= 6]
            if len(ranked_boats) < 2:
                continue
            ranked_boats = ranked_boats[:2]
            probabilities = third.get("probabilities") or {}
            confidence = sum(float(probabilities.get(str(x), 0.0) or 0.0) for x in ranked_boats)
            method = race.get("methods", {}).get(METHODS[0]) or race.get("methods", {}).get(METHODS[1]) or {}
            full = rows_to_values(method)
            base = list(full)[:5]
            if len(base) != 5:
                continue
            actual_third = outcome[1]
            third_hit = actual_third in ranked_boats
            base_hit = outcome[0] in base
            diagnostics["settled"] += 1
            diagnostics["third_top2_hits"] += int(third_hit)
            diagnostics["baseline_hits"] += int(base_hit)
            if third_hit and not base_hit and outcome[2] >= 10000:
                diagnostics["high_payout_third_hit_baseline_miss"] += 1
            row = {"key": key, "third_boats": ranked_boats, "third_confidence": round(confidence, 6),
                   "third_hit": third_hit, "winning": outcome[0], "payout": outcome[2],
                   "baseline": base, "conditional": {}}
            base_eval = evaluate(base, outcome)
            add(totals["baseline"], base_eval)
            add(daily[day]["baseline"], base_eval)
            if third_hit and not base_hit:
                diagnostics["third_hit_baseline_miss"] += 1
            for threshold in THRESHOLDS:
                name = f"conditional_{threshold:.2f}"
                picks, replacements, changed = select_conditional(base, full, ranked_boats, confidence, threshold)
                result = evaluate(picks, outcome)
                add(totals[name], result)
                add(daily[day][name], result)
                row["conditional"][name] = {"picks": picks, "replacements": changed}
                diagnostics[f"{name}_changed_races"] += int(replacements > 0)
                if third_hit and not base_hit and outcome[0] in picks:
                    diagnostics[f"{name}_recovered_third_hit_misses"] += 1
                if third_hit and not base_hit and outcome[2] >= 10000 and outcome[0] in picks:
                    diagnostics[f"{name}_recovered_high_payout"] += 1
            if third_hit and not base_hit and len(examples) < 30:
                examples.append(row)

    report = {
        "policy": "third-place-linked-exacta-conditional-v1",
        "research_only": True,
        "production_changed": False,
        "date_range": [args.start, args.end],
        "scope": "all settled races with saved exacta top-five and saved independent third-place top-two",
        "parameters": {"method_priority": list(METHODS), "thresholds": list(THRESHOLDS), "relative_min_probability": RELATIVE_MIN, "stake": STAKE},
        "baseline": rates(totals["baseline"]),
        "conditional": {k: rates(v) for k, v in totals.items() if k != "baseline"},
        "diagnostics": dict(diagnostics),
        "daily": {day: {k: rates(v) for k, v in values.items()} for day, values in sorted(daily.items())},
        "examples": examples,
    }
    best = None
    for name, result in report["conditional"].items():
        candidate = (result.get("hit_pct") or -1, result.get("roi_pct") or -1, name)
        if best is None or candidate > best[0]:
            best = (candidate, name)
    report["selection"] = {
        "best_by_hit_then_roi": best[1] if best else None,
        "adoption_gate": "not eligible until forward settled count >= 500 and conditional hit rate is not lower and ROI loss <= 3pp",
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"baseline": report["baseline"], "conditional": report["conditional"], "diagnostics": report["diagnostics"], "selection": report["selection"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

# trigger research workflow after workflow installation
