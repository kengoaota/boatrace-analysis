#!/usr/bin/env python3
"""Research-only variable purchase-count audit for every saved x20 method.

For each saved method, evaluate the first k saved tickets (k=1..available)
on the same race rows. Train-period k is selected only for reporting; the
holdout is evaluated without refitting. This is a fixed-prefix experiment,
not a production policy. No production files are changed.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

START = "2026-12-14"
TRAIN_END = "2026-12-21"
TEST_START = "2026-12-22"
END = "2026-12-25"
DATES = [f"2026-12-{day:02d}" for day in range(14, 26)]


def as_int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def load_method_rows(root, method):
    rows = []
    missing_days = []
    for date in DATES:
        path = root / date / "x20_forward_daily_v1.json"
        if not path.exists():
            missing_days.append(date)
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        records = ((obj.get("methods") or {}).get(method) or {}).get("races") or []
        for record in records:
            if not isinstance(record, dict):
                continue
            tickets = record.get("tickets")
            timestamp, cutoff = record.get("calculated_at"), record.get("cutoff")
            if not isinstance(tickets, list) or not tickets:
                continue
            if not timestamp or not cutoff or timestamp >= cutoff:
                continue
            if not record.get("official", False):
                continue
            actual = str(record.get("actual") or "").replace("-", "")
            if len(actual) not in (2, 3):
                continue
            picks = [str(ticket).replace("-", "") for ticket in tickets[:5]]
            if any(len(ticket) != len(actual) for ticket in picks):
                continue
            if len(set(picks)) != len(picks):
                continue
            paid = as_int(record.get("paid"))
            refund = as_int(record.get("refund"))
            if refund:
                continue
            if (actual in picks) != bool(record.get("hit")):
                continue
            if actual in picks and paid <= 0:
                continue
            if actual not in picks and paid != 0:
                continue
            rows.append({
                "date": date,
                "venue": str(record.get("key", "")).split("-")[0],
                "key": record.get("key"),
                "actual": actual,
                "legs": len(actual),
                "tickets": picks,
                "payout_yen": paid,
            })
    return rows, missing_days


def evaluate(rows, count):
    if not rows:
        return {
            "races": 0, "bets": 0, "stake_yen": 0, "payout_yen": 0,
            "profit_yen": 0, "hits": 0, "hit_rate_pct": None,
            "ticket_hit_rate_pct": None, "roi_pct": None,
            "roi_without_top3": None,
        }
    payout = 0
    hits = 0
    payments = []
    by_venue = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        picks = row["tickets"][:count]
        venue = row["venue"]
        vals = by_venue[venue]
        vals[0] += 1
        vals[1] += len(picks) * 100
        if row["actual"] in picks:
            hits += 1
            payout += row["payout_yen"]
            payments.append(row["payout_yen"])
            vals[2] += row["payout_yen"]
            vals[3] += 1
    races = len(rows)
    bets = sum(len(row["tickets"][:count]) for row in rows)
    stake = bets * 100
    payments.sort(reverse=True)
    top3 = sum(payments[:3])
    return {
        "races": races,
        "bets": bets,
        "stake_yen": stake,
        "payout_yen": payout,
        "profit_yen": payout - stake,
        "hits": hits,
        "hit_rate_pct": round(100 * hits / races, 3) if races else None,
        "ticket_hit_rate_pct": round(100 * hits / bets, 3) if bets else None,
        "roi_pct": round(100 * payout / stake, 3) if stake else None,
        "roi_without_top3": round(100 * (payout - top3) / stake, 3) if stake else None,
        "venues": {
            venue: {
                "races": vals[0],
                "bets": vals[0] * count,
                "stake_yen": vals[1],
                "payout_yen": vals[2],
                "hits": vals[3],
                "hit_rate_pct": round(100 * vals[3] / vals[0], 3) if vals[0] else None,
                "roi_pct": round(100 * vals[2] / vals[1], 3) if vals[1] else None,
            }
            for venue, vals in sorted(by_venue.items())
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    probe = []
    missing_days = set()
    for date in DATES:
        path = args.source_root / date / "x20_forward_daily_v1.json"
        if not path.exists():
            missing_days.add(date)
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        probe.extend((obj.get("methods") or {}).keys())
    methods = sorted(set(probe))
    results = {}
    for method in methods:
        raw_rows, missing = load_method_rows(args.source_root, method)
        missing_days.update(missing)
        if not raw_rows:
            continue
        for legs in sorted({row["legs"] for row in raw_rows}):
            rows = [row for row in raw_rows if row["legs"] == legs]
            train = [row for row in rows if row["date"] <= TRAIN_END]
            test = [row for row in rows if TEST_START <= row["date"] <= END]
            max_count = min(5, min(len(row["tickets"]) for row in rows))
            by_count = {}
            for count in range(1, max_count + 1):
                train_eval = evaluate(train, count)
                test_eval = evaluate(test, count)
                by_count[str(count)] = {
                    "train": train_eval,
                    "holdout": test_eval,
                }
            choices = []
            for count, data in by_count.items():
                train_eval = data["train"]
                if train_eval["roi_pct"] is not None and train_eval["hit_rate_pct"] is not None:
                    choices.append((float(train_eval["roi_pct"]) * float(train_eval["hit_rate_pct"]),
                                    float(train_eval["roi_pct"]),
                                    float(train_eval["hit_rate_pct"]), int(count)))
            selected = max(choices)[3] if choices else None
            result_key = f"{method}_{legs}way"
            results[result_key] = {
                "source_method": method,
                "market_type": f"{legs}-way",
                "records": len(rows),
                "train_records": len(train),
                "holdout_records": len(test),
                "available_ticket_count": max_count,
                "counts": by_count,
                "train_balanced_choice_count": selected,
                "selected_holdout": evaluate(test, selected) if selected else None,
            }

    report = {
        "status": "retrospective_research_only",
        "dates": [START, END],
        "train_dates": [START, TRAIN_END],
        "holdout_dates": [TEST_START, END],
        "methods": results,
        "selection_definition": "train roi_pct multiplied by train race hit_rate_pct; holdout is not refit",
        "primary_metrics": ["race_hit_rate_pct", "roi_pct"],
        "high_payout_contribution_is_supplementary": True,
        "no_production_change": True,
        "missing_days": sorted(missing_days),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {}
    for method, data in results.items():
        summary[method] = {
            count: {
                "holdout_hit_rate_pct": values["holdout"]["hit_rate_pct"],
                "holdout_roi_pct": values["holdout"]["roi_pct"],
                "holdout_profit_yen": values["holdout"]["profit_yen"],
                "holdout_bets": values["holdout"]["bets"],
            }
            for count, values in data["counts"].items()
        }
    print(json.dumps({
        "methods": summary,
        "train_balanced_choices": {
            method: data["train_balanced_choice_count"]
            for method, data in results.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
