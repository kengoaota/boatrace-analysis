#!/usr/bin/env python3
"""Dec-1-start variable-purchase audit for saved x20 forward rows.

Research-only. It unions official result archives from recovery/live branches,
keeps every confirmed result in the denominator, and never fabricates missing
x20 forecasts. Train is Dec 1-21; holdout is Dec 22-25.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

START = "2026-12-01"
TRAIN_END = "2026-12-21"
TEST_START = "2026-12-22"
END = "2026-12-25"
DATES = [f"2026-12-{day:02d}" for day in range(1, 26)]


def as_int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def evaluate(rows, count):
    if not rows:
        return {"races": 0, "bets": 0, "stake_yen": 0, "payout_yen": 0,
                "profit_yen": 0, "hits": 0, "hit_rate_pct": None,
                "ticket_hit_rate_pct": None, "roi_pct": None}
    payout = hits = 0
    by_venue = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        picks = row["tickets"][:count]
        vals = by_venue[row["venue"]]
        vals[0] += 1
        vals[1] += len(picks) * 100
        if row["actual"] in picks:
            hits += 1
            payout += row["payout_yen"]
            vals[2] += row["payout_yen"]
            vals[3] += 1
    races = len(rows)
    bets = sum(len(row["tickets"][:count]) for row in rows)
    stake = bets * 100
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
        "venues": {
            venue: {
                "races": vals[0], "bets": vals[1], "stake_yen": vals[1],
                "payout_yen": vals[2], "hits": vals[3],
                "hit_rate_pct": round(100 * vals[3] / vals[0], 3) if vals[0] else None,
                "roi_pct": round(100 * vals[2] / vals[1], 3) if vals[1] else None,
            }
            for venue, vals in sorted(by_venue.items())
        },
    }


def load_rows(root, method):
    rows = []
    for date in DATES:
        path = root / date / "x20_forward_daily_v1.json"
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        records = ((obj.get("methods") or {}).get(method) or {}).get("races") or []
        for record in records:
            if not isinstance(record, dict):
                continue
            tickets = record.get("tickets")
            timestamp, cutoff = record.get("calculated_at"), record.get("cutoff")
            if not isinstance(tickets, list) or not tickets or not timestamp or not cutoff:
                continue
            if timestamp >= cutoff or not record.get("official", False):
                continue
            actual = str(record.get("actual") or "").replace("-", "")
            if len(actual) not in (2, 3):
                continue
            picks = [str(ticket).replace("-", "") for ticket in tickets[:5]]
            if any(len(ticket) != len(actual) for ticket in picks) or len(set(picks)) != len(picks):
                continue
            paid, refund = as_int(record.get("paid")), as_int(record.get("refund"))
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
    unique = {}
    for row in rows:
        unique[(row["date"], row["key"])] = row
    return list(unique.values())


def official_races(roots):
    races = set()
    found_days = set()
    for root in roots:
        for date in DATES:
            directory = root / "live" / date / "results"
            if not directory.exists():
                continue
            for path in directory.glob("*.json"):
                try:
                    obj = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if obj.get("status") != "confirmed":
                    continue
                venue, race = obj.get("venue"), obj.get("race")
                if venue is None or race is None:
                    continue
                races.add((date, f"{int(venue):02d}-{int(race):02d}"))
                found_days.add(date)
    return races, found_days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--live-root", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    official_set, found_result_days = official_races(args.live_root)
    available_prediction_days = [
        date for date in DATES
        if (args.source_root / date / "x20_forward_daily_v1.json").exists()
    ]
    missing_prediction_days = [date for date in DATES if date not in available_prediction_days]
    missing_result_days = [date for date in DATES if date not in found_result_days]

    probe = []
    for date in available_prediction_days:
        obj = json.loads((args.source_root / date / "x20_forward_daily_v1.json").read_text(encoding="utf-8"))
        probe.extend((obj.get("methods") or {}).keys())

    results = {}
    for method in sorted(set(probe)):
        raw = load_rows(args.source_root, method)
        for legs in sorted({row["legs"] for row in raw}):
            rows = [row for row in raw if row["legs"] == legs]
            train = [row for row in rows if row["date"] <= TRAIN_END]
            holdout = [row for row in rows if TEST_START <= row["date"] <= END]
            max_count = min(5, min(len(row["tickets"]) for row in rows))
            counts = {}
            for count in range(1, max_count + 1):
                tr = evaluate(train, count)
                ho = evaluate(holdout, count)
                full = evaluate(rows, count)
                full["official_races"] = len(official_set)
                full["prediction_races"] = len({(r["date"], r["key"]) for r in rows})
                full["missing_prediction_races"] = len(official_set - {(r["date"], r["key"]) for r in rows})
                full["prediction_coverage_all_races_pct"] = round(
                    100 * full["prediction_races"] / len(official_set), 3
                ) if official_set else None
                full["hit_rate_all_races_pct"] = round(
                    100 * full["hits"] / len(official_set), 3
                ) if official_set else None
                counts[str(count)] = {"full": full, "train": tr, "holdout": ho}
            choices = [
                (float(v["train"]["roi_pct"]) * float(v["train"]["hit_rate_pct"]), int(k))
                for k, v in counts.items()
                if v["train"]["roi_pct"] is not None and v["train"]["hit_rate_pct"] is not None
            ]
            selected = max(choices)[1] if choices else None
            key = f"{method}_{legs}way"
            results[key] = {
                "source_method": method,
                "market_type": f"{legs}-way",
                "records": len(rows),
                "train_records": len(train),
                "holdout_records": len(holdout),
                "available_ticket_count": max_count,
                "counts": counts,
                "train_balanced_choice_count": selected,
                "selected_holdout": evaluate(holdout, selected) if selected else None,
            }

    report = {
        "status": "retrospective_research_only",
        "requested_date_range": [START, END],
        "train_dates": [START, TRAIN_END],
        "holdout_dates": [TEST_START, END],
        "official_confirmed_races": len(official_set),
        "official_result_missing_days": missing_result_days,
        "prediction_files_found_days": available_prediction_days,
        "prediction_files_missing_days": missing_prediction_days,
        "methods": results,
        "denominator_definition": "union of confirmed official result files from recovery/live sources",
        "limitation": "No authentic saved x20_forward_daily_v1 forecast was present for 2026-12-01 through 2026-12-11; those days remain uncovered rather than being reconstructed.",
        "primary_metrics": ["hit_rate_all_races_pct", "roi_pct", "prediction_coverage_all_races_pct", "profit_yen"],
        "high_payout_contribution_is_supplementary": True,
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {}
    for key, data in results.items():
        compact[key] = {
            count: {
                "train_records": values["train"]["races"],
                "holdout_records": values["holdout"]["races"],
                "holdout_hit_rate_pct": values["holdout"]["hit_rate_pct"],
                "holdout_roi_pct": values["holdout"]["roi_pct"],
                "holdout_profit_yen": values["holdout"]["profit_yen"],
                "full_coverage_pct": values["full"]["prediction_coverage_all_races_pct"],
                "full_all_race_hit_rate_pct": values["full"]["hit_rate_all_races_pct"],
            }
            for count, values in data["counts"].items()
        }
    print(json.dumps({
        "official_confirmed_races": len(official_set),
        "prediction_files_found_days": available_prediction_days,
        "prediction_files_missing_days": missing_prediction_days,
        "official_result_missing_days": missing_result_days,
        "methods": compact,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
