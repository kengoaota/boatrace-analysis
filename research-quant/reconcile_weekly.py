"""Settle saved weekly candidates against confirmed official results."""
from collections import Counter
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo
import json
import math
import os
import re
import sys

JST = ZoneInfo("Asia/Tokyo")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def stamp(s):
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        raise ValueError("timezone missing")
    return dt.astimezone(JST)


def valid(candidate):
    if candidate is None:
        return True
    return (re.fullmatch("[1-6]-[1-6]-[1-6]", candidate["combination"])
            and len(set(candidate["combination"].split("-"))) == 3
            and 0 < float(candidate["probability"]) <= 1
            and math.isfinite(float(candidate["expected_return"])))


def ledger(source, live, recovery, weekly, settle, start):
    lo = start - timedelta(days=28)
    as_of = datetime.combine(start, time.min, JST)
    rules = {weekly.rule_key(*rule) for rule in weekly.RULES}
    eligible = {}
    diagnostics = Counter()
    for path in sorted(source.glob("*/races/*.json")):
        day = date.fromisoformat(path.parent.parent.name)
        if not lo <= day < start:
            continue
        row = read(path)
        try:
            candidates = row.get("weekly_candidates")
            if candidates is None:
                diagnostics["without_saved_36_candidates"] += 1
                continue
            v, r = map(int, row["key"].split("-"))
            if not (1 <= v <= 24 and 1 <= r <= 12):
                raise ValueError("race identity")
            cut, calc = stamp(row["cutoff"]), stamp(row["calculated_at"])
            odds = [stamp(s) for s in row["odds_fetched_at"]]
            if (row["quality"] != "prospective_research_only" or row["history_mode"] != "complete_BK"
                    or row["history_through"] != str(day - timedelta(days=1)) or cut.date() != day
                    or not 540 <= (cut - calc).total_seconds() <= 720
                    or not calc <= stamp(row["save_attempt_at"]) < cut
                    or len(odds) != 2 or any(not 540 <= (cut - t).total_seconds() <= 720 or t > calc for t in odds)
                    or set(candidates) != rules or not all(valid(c) for c in candidates.values())
                    or not re.fullmatch("[0-9a-f]{40}", row["input_commit"])):
                raise ValueError("cutoff, prior history or candidate provenance")
            race = day, v, r
            key = f"{v:02}-{r:02}"
            if path.name != f"{key}-{cut:%H%M}.json":
                raise ValueError("file identity")
            official = live / str(day)
            schedule = read(official / "schedule.json").get("races", {}).get(key, {})
            if schedule.get("deadline_jst") != cut.strftime("%H:%M"):
                diagnostics["schedule_missing_or_mismatch"] += 1
                continue
            raw_path = official / "results" / f"{key}.json"
            if not raw_path.is_file():
                raw_path = recovery / str(day) / "results" / f"{key}.json"
            raw = read(raw_path)
            uri = urlsplit(raw.get("source", ""))
            if (uri.hostname != "www.boatrace.jp" or not uri.path.endswith("/raceresult")
                    or parse_qs(uri.query) != {"hd": [day.strftime("%Y%m%d")], "jcd": [f"{v:02}"], "rno": [str(r)]}):
                diagnostics["official_result_missing_or_wrong_identity"] += 1
                continue
            if stamp(raw["fetched_at"]) >= as_of:
                diagnostics["official_result_arrived_after_week_start"] += 1
                continue
            result = settle(raw, cut)
            if result is None:
                diagnostics["unsettled_or_nonstandard"] += 1
                continue
            if race not in eligible or calc < eligible[race][0]:
                eligible[race] = calc, {
                    "date": str(day), "venue": v, "race": r, "candidates": candidates,
                    "winner": result[0], "payout": result[1], "recorded_at": row["calculated_at"],
                    "cutoff": row["cutoff"], "prediction_commit": row["input_commit"],
                    "prediction_sha256": sha256(path.read_bytes()).hexdigest(),
                    "result_sha256": sha256(raw_path.read_bytes()).hexdigest(),
                }
        except (TypeError, ValueError, KeyError):
            diagnostics["invalid_saved_record"] += 1
    rows = [x[1] for _, x in sorted(eligible.items())]
    return rows, dict(diagnostics)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    pinned, official, shadow, live, recovery, day, out = sys.argv[1:]
    sys.path[:0] = [str(Path(pinned) / "generations/v3.0-weekly-live-20261205"), str(Path(official) / "scripts")]
    import weekly
    from quant_weekly_recovery import result
    day = date.fromisoformat(day)
    start = weekly.week_start(day)
    rows, reasons = ledger(Path(shadow), Path(live), Path(recovery), weekly, result, start)
    plan = weekly.select(rows, day)
    if len(rows) != plan["settled_races"] or any(r["date"] >= str(start) for r in rows):
        raise ValueError("Weekly reconciliation mismatch")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "settled-candidates.json", rows)
    dump(out / "plan.json", plan)
    summary = {"prior_from": plan["prior_from"], "prior_through": plan["prior_through"], "reconciled_races": len(rows),
               "by_day": Counter(x["date"] for x in rows), "rejections": reasons,
               "venue_status": Counter(v["status"] for v in plan["venues"].values()),
               "largest_prior_bets": max(v["prior_bets"] for v in plan["venues"].values()),
               "settlement_as_of": datetime.combine(start, time.min, JST).isoformat(),
               "settlement_source": "Only official results fetched before the target week enter the plan."}
    dump(out / "summary.json", summary)
    dump(out / "manifest.json", {"schema": 1, "signature": os.environ["WEEKLY_SIGNATURE"],
         "parent_generation": os.environ.get("WEEKLY_PARENT") or None, "run_id": os.environ["GITHUB_RUN_ID"],
         "source_commit": os.environ["GITHUB_SHA"], "inputs": json.loads(os.environ["WEEKLY_INPUTS"]),
         "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.json"))}})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
