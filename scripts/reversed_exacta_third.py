"""Research the user's pattern: reverse each exacta pick and append the predicted third boat.

Example: exacta 1-5 + predicted third 4 -> reversed trifecta 5-1-4.
Research only; no production forecast is changed.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from third_exacta_conditional import BASE_REF, THIRD_REF, days, git_json


STAKE = 100


def norm(value):
    return unicodedata.normalize("NFKC", str(value or "")).strip()


def digits(value):
    return re.findall(r"[1-6]", norm(value))


def parse_outcome(raw):
    if not isinstance(raw, dict) or raw.get("status") != "confirmed":
        return None
    exacta = trifecta = None
    exacta_payout = trifecta_payout = 0
    finish = {}
    for table in raw.get("tables", []):
        if not table:
            continue
        header = [norm(x) for x in table[0]]
        if header[:2] == ["着", "枠"]:
            for row in table[1:]:
                if len(row) >= 2:
                    place = digits(row[0])
                    lane = digits(row[1])
                    if place and lane and place[0] in "123" and lane[0] in "123456":
                        finish[int(place[0])] = int(lane[0])
        if header[:2] == ["勝式", "組番"]:
            for row in table[1:]:
                if len(row) < 3:
                    continue
                market = norm(row[0])
                nums = digits(row[1])
                amount = re.sub(r"[^0-9]", "", norm(row[2]))
                if market == "2連単" and len(nums) >= 2:
                    exacta = f"{nums[0]}-{nums[1]}"
                    exacta_payout = int(amount or 0)
                elif market == "3連単" and len(nums) >= 3:
                    trifecta = f"{nums[0]}-{nums[1]}-{nums[2]}"
                    trifecta_payout = int(amount or 0)
    if not exacta and 1 in finish and 2 in finish:
        exacta = f"{finish[1]}-{finish[2]}"
    if not trifecta and all(x in finish for x in (1, 2, 3)):
        trifecta = f"{finish[1]}-{finish[2]}-{finish[3]}"
    if not exacta or not trifecta:
        return None
    return {
        "exacta": exacta,
        "trifecta": trifecta,
        "exacta_payout": exacta_payout,
        "trifecta_payout": trifecta_payout,
        "third": int(trifecta.split("-")[2]),
    }


def blank():
    return {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}


def add(dst, src):
    for key in blank():
        dst[key] += src.get(key, 0)


def rates(row):
    return {
        **row,
        "hit_pct": round(100 * row["hits"] / row["settled"], 2) if row["settled"] else None,
        "roi_pct": round(100 * row["revenue"] / row["stake"], 2) if row["stake"] else None,
    }


def evaluate(picks, outcome):
    row = blank()
    if not outcome or not picks:
        return row
    row["settled"] = 1
    row["stake"] = len(picks) * STAKE
    if outcome["trifecta"] in picks:
        row["hits"] = 1
        row["revenue"] = outcome["trifecta_payout"]
    return row


def unique_reverse_candidates(base, third_boats, count, third_count):
    selected = []
    for pair in base[:count]:
        parts = pair.split("-")
        if len(parts) != 2:
            continue
        reversed_pair = f"{parts[1]}-{parts[0]}"
        for third in third_boats[:third_count]:
            if third in parts:
                continue
            ticket = f"{parts[1]}-{parts[0]}-{third}"
            if ticket not in selected:
                selected.append(ticket)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default="2026-12-23")
    parser.add_argument("--out", default="research/reversed_exacta_third_v1.json")
    args = parser.parse_args()

    # threshold is the summed probability of the two saved third-place candidates.
    # None keeps the original unfiltered candidate set.
    configs = {
        "reverse_top1_third1": (1, 1, None),
        "reverse_top3_third1": (3, 1, None),
        "reverse_top5_third1": (5, 1, None),
        "reverse_top3_third2": (3, 2, None),
        "reverse_top5_third2": (5, 2, None),
        "reverse_top3_third2_t45": (3, 2, 0.45),
        "reverse_top3_third2_t50": (3, 2, 0.50),
        "reverse_top3_third2_t55": (3, 2, 0.55),
        "reverse_top3_third2_t60": (3, 2, 0.60),
        "reverse_top5_third2_t50": (5, 2, 0.50),
    }
    totals = {name: blank() for name in configs}
    daily = defaultdict(lambda: {name: blank() for name in configs})
    diagnostics = Counter()
    high_examples = []
    pattern_examples = []

    for day in days(args.start, args.end):
        exacta_day = git_json(BASE_REF, f"live/{day}/exacta_latest.json") or {}
        third_day = git_json(THIRD_REF, f"historical/third_place_{day}.json") or {}
        third_by_key = {
            str(row.get("venue", "")).zfill(2) + "-" + str(row.get("race", "")).zfill(2): row
            for row in third_day.get("races", []) if isinstance(row, dict)
        }
        for race in exacta_day.get("races", []):
            key = str(race.get("key", ""))
            outcome = parse_outcome(git_json(BASE_REF, f"live/{day}/results/{key}.json"))
            third = third_by_key.get(key)
            if not outcome or not third:
                continue
            ranked = [int(x) for x in (third.get("ranked_boats") or [])
                      if str(x).isdigit() and 1 <= int(x) <= 6][:2]
            if len(ranked) < 2:
                continue
            method = race.get("methods", {}).get("exacta_market_15m") or race.get("methods", {}).get("exacta_market") or {}
            rows = method.get("ranked") or []
            base = []
            for row in rows[:5]:
                nums = digits(row.get("combination"))
                if len(nums) >= 2 and nums[0] != nums[1]:
                    pair = f"{nums[0]}-{nums[1]}"
                    if pair not in base:
                        base.append(pair)
            if len(base) != 5:
                continue
            diagnostics["settled"] += 1
            third_hit = outcome["third"] in ranked
            diagnostics["third_top2_hits"] += int(third_hit)
            actual_pair = outcome["trifecta"].split("-", 2)[:2]
            actual_pair = "-".join(actual_pair)
            reversed_base = {f"{pair.split('-')[1]}-{pair.split('-')[0]}" for pair in base}
            pattern = actual_pair in reversed_base and third_hit
            diagnostics["reverse_pair_and_third_hit"] += int(pattern)
            diagnostics["high_payout_races"] += int(outcome["trifecta_payout"] >= 10000)
            diagnostics["high_payout_pattern_hits"] += int(pattern and outcome["trifecta_payout"] >= 10000)
            probabilities = third.get("probabilities") or {}
            third_confidence = sum(
                float(probabilities.get(str(boat), probabilities.get(boat, 0)) or 0)
                for boat in ranked
            )
            example = {
                "day": day, "key": key, "base_exacta": base,
                "third_boats": ranked, "third_confidence": round(third_confidence, 4),
                "winning_trifecta": outcome["trifecta"],
                "trifecta_payout": outcome["trifecta_payout"],
            }
            if pattern and len(pattern_examples) < 40:
                pattern_examples.append(example)
            if pattern and outcome["trifecta_payout"] >= 10000 and len(high_examples) < 40:
                high_examples.append(example)
            for name, (pair_count, third_count, threshold) in configs.items():
                if threshold is not None and third_confidence < threshold:
                    continue
                picks = unique_reverse_candidates(base, ranked, pair_count, third_count)
                result = evaluate(picks, outcome)
                add(totals[name], result)
                add(daily[day][name], result)
                diagnostics[f"{name}_activated"] += 1
                diagnostics[f"{name}_high_payout_hits"] += int(
                    outcome["trifecta_payout"] >= 10000 and outcome["trifecta"] in picks
                )

    report = {
        "policy": "reversed-exacta-plus-predicted-third-v1",
        "research_only": True,
        "production_changed": False,
        "date_range": [args.start, args.end],
        "definition": "For each saved exacta pair ab, generate ba plus the predicted third boat c; e.g. 15 + third 4 -> 514.",
        "stake_per_ticket": STAKE,
        "baseline_scope": "same settled races with saved exacta top-five and saved third-place top-two",
        "results": {name: rates(row) for name, row in totals.items()},
        "diagnostics": dict(diagnostics),
        "daily": {day: {name: rates(row) for name, row in rows.items()} for day, rows in sorted(daily.items())},
        "pattern_examples": pattern_examples,
        "high_payout_pattern_examples": high_examples,
        "adoption_gate": "research only; adopt only if forward hit rate and ROI remain acceptable across all races",
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "results": report["results"],
        "diagnostics": report["diagnostics"],
        "high_payout_pattern_examples": report["high_payout_pattern_examples"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

# trigger workflow
