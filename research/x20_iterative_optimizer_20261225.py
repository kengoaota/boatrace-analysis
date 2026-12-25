#!/usr/bin/env python3
"""Research-only x20 threshold and band allocation search. No production writes, no synthetic fills.

Input CSVs:
 races: date,venue,race_id,winning_combination
 candidates: date,venue,race_id,combination,odds,probability
 Optional candidates: volatility_class, snapshot_at, cutoff_at
 odds and probability MUST be available before cutoff. Candidate odds must be
 a pre-race snapshot; race results must not appear in candidates.
"""
import argparse
import csv
import itertools
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

THRESHOLDS = (0, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30)
CAPS = (1, 2, 3, 4, 5)
BANDS = ((20, 50), (50, 100), (100, float("inf")))
METHODS = ("baseline_221", "ev_top5", "ev_threshold", "band_alloc_ev")
TRAIN_END = "2026-12-21"
HOLDOUT_START = "2026-12-22"
HOLDOUT_END = "2026-12-24"


def load_csv(path, fields):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        missing = set(fields) - set(rd.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(rd)


def key(row):
    return (row["date"], row["venue"], row["race_id"])


def validate(races, candidates):
    race_map = {}
    for r in races:
        k = key(r)
        date.fromisoformat(k[0])
        if k in race_map:
            raise ValueError(f"duplicate race in manifest: {k}")
        win = r["winning_combination"].strip()
        if not win:
            raise ValueError(f"unsettled race in evaluation manifest: {k}")
        race_map[k] = {"combination": win, "winning_payout_yen": float(r.get("winning_payout_yen") or 0)}
    groups = defaultdict(list)
    seen = set()
    for c in candidates:
        k = key(c)
        if k not in race_map:
            raise ValueError(f"candidate absent from race manifest: {k}")
        pair = (k, c["combination"])
        if pair in seen:
            raise ValueError(f"duplicate snapshot candidate: {pair}")
        seen.add(pair)
        o, p = float(c["odds"]), float(c["probability"])
        if not (1 <= o <= 100000 and 0 <= p <= 1):
            raise ValueError(f"invalid odds/probability at {pair}")
        if c.get("snapshot_at") and c.get("cutoff_at") and c["snapshot_at"] >= c["cutoff_at"]:
            raise ValueError(f"post-cutoff odds in {pair}")
        c["odds_float"], c["ev_float"] = o, o * p
        groups[k].append(c)
    return race_map, groups


def band_index(odds):
    return next((i for i, (lo, hi) in enumerate(BANDS) if lo <= odds < hi), None)


def choose(rows, method, threshold, cap, volatility_alloc):
    if method == "baseline_221":
        alloc = (2, 2, 1)
    elif method == "band_alloc_ev":
        alloc = volatility_alloc
    else:
        alloc = None
    eligible = [c for c in rows if band_index(c["odds_float"]) is not None]
    if method in ("ev_threshold", "band_alloc_ev"):
        eligible = [c for c in eligible if c["ev_float"] >= threshold]
    if alloc is None:
        return sorted(eligible, key=lambda c: (-c["ev_float"], c["combination"]))[:cap]
    out = []
    for b, count in enumerate(alloc):
        subset = sorted((c for c in eligible if band_index(c["odds_float"]) == b),
                        key=lambda c: (-c["ev_float"], c["combination"]))
        out.extend(subset[:min(count, cap - len(out))])
    # B0 uses fixed 5-point budget; missing candidates are reported, not invented.
    return out[:cap]


def evaluate(keys, race_map, groups, method, threshold=0, cap=5, alloc=(2, 2, 1)):
    bet, payout, hits, bet_races, missing, skipped = 0, 0.0, 0, 0, 0, 0
    hit_payouts = []
    per_venue = defaultdict(lambda: [0, 0, 0.0, 0])
    for k in keys:
        rows = groups.get(k, [])
        v = per_venue[k[1]]
        v[0] += 1
        if not rows:
            missing += 1
            continue
        picks = choose(rows, method, threshold, cap, alloc)
        if not picks:
            skipped += 1
            continue
        bet_races += 1
        bet += 100 * len(picks)
        v[1] += 100 * len(picks)
        v[3] += 1
        for c in picks:
            if c["combination"] == race_map[k]["combination"]:
                hits += 1
                paid = race_map[k]["winning_payout_yen"] if race_map[k]["winning_payout_yen"] > 0 else 100 * c["odds_float"]
                payout += paid
                v[2] += paid
                hit_payouts.append(paid)
    ordered = sorted(hit_payouts, reverse=True)
    result = dict(races_total=len(keys), races_missing=missing, races_skipped=skipped,
                  races_bet=bet_races, bets=bet // 100, hits=hits, bet_yen=bet,
                  payout_yen=round(payout, 2), net_yen=round(payout - bet, 2),
                  roi_pct=round(100 * payout / bet, 3) if bet else None,
                  hit_rate_bet_races_pct=round(100 * hits / bet_races, 3) if bet_races else None,
                  coverage_all_races_pct=round(100 * bet_races / len(keys), 3) if keys else None)
    for n in (1, 3, 5):
        result[f"roi_without_top{n}"] = round(100 * (payout - sum(ordered[:n])) / bet, 3) if bet else None
    result["venues"] = {venue: dict(races=x[0], bet_yen=x[1], payout_yen=round(x[2], 2),
                                     bet_races=x[3], roi_pct=round(100*x[2]/x[1], 3) if x[1] else None)
                        for venue, x in sorted(per_venue.items())}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--races", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--output", default="research/results/x20_iterative_20261225.json")
    args = ap.parse_args()
    races = load_csv(args.races, ("date", "venue", "race_id", "winning_combination"))
    candidates = load_csv(args.candidates, ("date", "venue", "race_id", "combination", "odds", "probability"))
    race_map, groups = validate(races, candidates)
    training = sorted(k for k in race_map if k[0] <= TRAIN_END)
    holdout = sorted(k for k in race_map if HOLDOUT_START <= k[0] <= HOLDOUT_END)
    if not training or not holdout:
        raise ValueError("Both 12/14-12/21 training and 12/22-12/24 holdout data required")
    if len(set(k[1] for k in race_map)) < 24:
        print("WARNING: fewer than 24 venues in manifest; coverage is incomplete")
    configs = [("baseline_221", 0, 5, (2, 2, 1)),
               ("ev_top5", 0, 5, (2, 2, 1))]
    for threshold, cap in itertools.product(THRESHOLDS[1:], CAPS):
        configs.append(("ev_threshold", threshold, cap, (2, 2, 1)))
        for alloc in ((3, 1, 1), (2, 2, 1), (1, 2, 2), (1, 3, 1)):
            configs.append(("band_alloc_ev", threshold, cap, alloc))
    trials = []
    for method, threshold, cap, alloc in configs:
        result = evaluate(training, race_map, groups, method, threshold, cap, alloc)
        trials.append((result["roi_pct"] if result["roi_pct"] is not None else -1,
                       result["net_yen"], method, threshold, cap, alloc, result))
    # Selecting by TRAIN only. Holdout is evaluated exactly once for the selected config.
    valid = [x for x in trials if x[6]["races_bet"] >= 20]
    if not valid:
        raise ValueError("Fewer than 20 eligible betting races; insufficient support for optimization")
    best = max(valid, key=lambda x: (x[0], x[1]))
    _, _, method, threshold, cap, alloc, training_metrics = best
    baseline_train = evaluate(training, race_map, groups, "baseline_221")
    baseline_holdout = evaluate(holdout, race_map, groups, "baseline_221")
    selected_holdout = evaluate(holdout, race_map, groups, method, threshold, cap, alloc)
    report = dict(status="uncalibrated_market_proxy_not_x20", min_train_bet_races=20, selected_on="train_only",
                  training_dates=[training[0][0], training[-1][0]],
                  holdout_dates=[holdout[0][0], holdout[-1][0]],
                  candidate_config=dict(method=method, threshold=threshold,
                                        max_picks=cap, band_allocation=list(alloc)),
                  baseline_train=baseline_train, selected_train=training_metrics,
                  baseline_holdout=baseline_holdout, selected_holdout=selected_holdout,
                  all_trials_train=[dict(method=x[2], threshold=x[3], max_picks=x[4],
                                         allocation=list(x[5]), roi_pct=x[6]["roi_pct"],
                                         races_bet=x[6]["races_bet"]) for x in trials],
                  caveat="MARKET PROXY, NOT x20 and NOT calibrated; no evidence for x20 adoption. "
                         "Holdout is not independent again after inspection.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("candidate_config", "baseline_holdout", "selected_holdout")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
