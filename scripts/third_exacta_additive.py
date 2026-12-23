"""Research additive exacta candidates linked to third-place top-two forecasts."""
from __future__ import annotations
import argparse, json, math, re
from collections import Counter, defaultdict
from pathlib import Path
from exacta_full30_selector import reconstructed_methods
from third_exacta_conditional import (
    BASE_REF, THIRD_REF, days, git_json, parse_result, rows_to_values
)

THRESHOLDS = (0.35, 0.40, 0.45, 0.50)
K_VALUES = (1, 2)

def timed_odds(day, race):
    cutoff = str(race.get("cutoff", ""))
    hhmm = cutoff[11:16].replace(":", "") if len(cutoff) >= 16 else ""
    if not hhmm:
        return {}
    for slot in (15, 9):
        raw = git_json(BASE_REF, f"live/{day}/timed/{race.get('key')}/{hhmm}-{slot:02d}.json") or {}
        odds = raw.get("pages", {}).get("odds2tf", {}).get("exacta", {}).get("odds", {})
        if isinstance(odds, dict) and odds:
            out = {}
            for key, value in odds.items():
                digits = re.findall(r"[1-6]", str(key))
                if len(digits) >= 2 and digits[0] != digits[1]:
                    try:
                        out[f"{digits[0]}-{digits[1]}"] = float(value)
                    except (TypeError, ValueError):
                        pass
            if out:
                return out
    return {}
BASE_STAKE = 500
ADD_STAKE = 100


def blank():
    return {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}


def add(a, b):
    for key in blank():
        a[key] += b.get(key, 0)


def eval_picks(picks, outcome):
    row = blank()
    if not outcome:
        return row
    row["settled"] = 1
    row["stake"] = BASE_STAKE + max(0, len(picks) - 5) * ADD_STAKE
    if outcome[0] in picks:
        row["hits"] = 1
        row["revenue"] = outcome[2]
    return row


def rates(row):
    return {
        **row,
        "hit_pct": round(100 * row["hits"] / row["settled"], 2) if row["settled"] else None,
        "roi_pct": round(100 * row["revenue"] / row["stake"], 2) if row["stake"] else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default="2026-12-23")
    parser.add_argument("--out", default="research/third_exacta_additive_v1.json")
    args = parser.parse_args()

    configs = [f"add_{t:.2f}_k{k}" for t in THRESHOLDS for k in K_VALUES]
    totals = {"baseline_5": blank(), **{name: blank() for name in configs}}
    diagnostics = Counter()
    daily = defaultdict(lambda: {name: blank() for name in totals})
    examples = []
    high_examples = []

    for day in days(args.start, args.end):
        exacta_day = git_json(BASE_REF, f"live/{day}/exacta_latest.json") or {}
        third_day = git_json(THIRD_REF, f"historical/third_place_{day}.json") or {}
        third_by_key = {
            str(x.get("venue", "")).zfill(2) + "-" + str(x.get("race", "")).zfill(2): x
            for x in third_day.get("races", []) if isinstance(x, dict)
        }
        for race in exacta_day.get("races", []):
            key = str(race.get("key", ""))
            outcome = parse_result(git_json(BASE_REF, f"live/{day}/results/{key}.json"))
            third = third_by_key.get(key)
            if not outcome or not third:
                continue
            ranked = [int(x) for x in (third.get("ranked_boats") or [])
                      if str(x).isdigit() and 1 <= int(x) <= 6][:2]
            if len(ranked) < 2:
                continue
            probs = third.get("probabilities") or {}
            confidence = sum(float(probs.get(str(x), 0) or 0) for x in ranked)
            method = race.get("methods", {}).get("exacta_market_15m") or race.get("methods", {}).get("exacta_market") or {}
            base_values = rows_to_values(method)
            base = list(base_values)[:5]
            if len(base) != 5:
                continue
            reconstructed = reconstructed_methods(day, race)
            union_scores = defaultdict(float)
            union_support = Counter()
            for source_values in reconstructed.values():
                if not source_values:
                    continue
                peak = max(float(value) for value in source_values.values())
                if peak <= 0:
                    continue
                for pair, value in source_values.items():
                    union_scores[pair] += float(value) / peak
                    union_support[pair] += 1
            if union_scores:
                ordered_values = sorted(
                    union_scores.items(),
                    key=lambda item: (-item[1], -union_support[item[0]], item[0])
                )
                full = {pair: {"probability": float(value), "rank": rank}
                        for rank, (pair, value) in enumerate(ordered_values)}
            else:
                full = base_values
            third_prob = {int(boat): float(probs.get(str(boat), 0) or 0) for boat in range(1, 7)}
            market_odds = timed_odds(day, race)
            def soft_score(pair):
                # Third-place candidates are evidence, not hard exclusions.
                residual = sum(third_prob.get(int(boat), 0.0) for boat in pair.split("-"))
                probability_score = full[pair]["probability"] / (1.0 + 2.0 * residual)
                odds = min(max(market_odds.get(pair, 0.0), 0.0), 100.0)
                value_bonus = 1.0 + 0.25 * math.log1p(odds)
                reverse_bonus = 1.75 if int(pair[0]) != 1 else 1.0
                return probability_score * value_bonus * reverse_bonus
            pool = [pair for pair in full if pair not in base]
            pool.sort(key=lambda pair: (-soft_score(pair), full[pair]["rank"], pair))
            base_hit = outcome[0] in base
            if outcome[1] in ranked and not base_hit and outcome[2] >= 10000:
                high_examples.append({
                    "day": day, "key": key, "winning": outcome[0], "payout": outcome[2],
                    "third_boats": ranked, "base": base,
                    "winning_in_union": outcome[0] in full,
                    "union_rank": full.get(outcome[0], {}).get("rank"),
                    "union_top5": list(full)[:5],
                    "source_presence": [name for name, values in reconstructed.items()
                                        if outcome[0] in values],
                    "candidate_pool_top5": pool[:5],
                })
            third_hit = outcome[1] in ranked
            diagnostics["settled"] += 1
            diagnostics["third_top2_hits"] += int(third_hit)
            diagnostics["baseline_hits"] += int(base_hit)
            if third_hit and not base_hit:
                diagnostics["third_hit_baseline_miss"] += 1
                diagnostics["high_payout_third_hit_baseline_miss"] += int(outcome[2] >= 10000)
            add(totals["baseline_5"], eval_picks(base, outcome))
            add(daily[day]["baseline_5"], eval_picks(base, outcome))
            row = {"day": day, "key": key, "winning": outcome[0], "payout": outcome[2],
                   "third_boats": ranked, "third_confidence": round(confidence, 6),
                   "third_hit": third_hit, "baseline": base, "candidates": {}}
            for threshold in THRESHOLDS:
                for k in K_VALUES:
                    name = f"add_{threshold:.2f}_k{k}"
                    added = pool[:k] if confidence >= threshold else []
                    picks = base + added
                    result = eval_picks(picks, outcome)
                    add(totals[name], result)
                    add(daily[day][name], result)
                    diagnostics[f"{name}_activated"] += int(bool(added))
                    recovered = third_hit and not base_hit and outcome[0] in picks
                    diagnostics[f"{name}_recovered_third_hit_misses"] += int(recovered)
                    diagnostics[f"{name}_recovered_high_payout"] += int(recovered and outcome[2] >= 10000)
                    row["candidates"][name] = added
            if third_hit and not base_hit and len(examples) < 30:
                examples.append(row)

    report = {
        "policy": "third-place-linked-exacta-additive-v1",
        "research_only": True,
        "production_changed": False,
        "date_range": [args.start, args.end],
        "scope": "all settled races with saved exacta top-five and saved independent third-place top-two",
        "parameters": {"thresholds": THRESHOLDS, "added_ticket_counts": K_VALUES, "base_stake": BASE_STAKE, "added_ticket_stake": ADD_STAKE},
        "baseline": rates(totals["baseline_5"]),
        "additive": {k: rates(v) for k, v in totals.items() if k != "baseline_5"},
        "diagnostics": dict(diagnostics),
        "daily": {d: {k: rates(v) for k, v in rows.items()} for d, rows in sorted(daily.items())},
        "examples": examples,
        "high_payout_examples": high_examples,
        "adoption_gate": "research only; retain the original five unless forward validation confirms added ROI and no unacceptable hit-rate dilution",
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\\n")
    print(json.dumps({"baseline": report["baseline"], "additive": report["additive"], "diagnostics": report["diagnostics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
