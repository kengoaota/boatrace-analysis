#!/usr/bin/env python3
"""Walk-forward backfill for the independent exact-third-place model.

Only morning entry snapshots fetched before the race cutoff are eligible.
Official result files are used for the actual third-place label.  Missing
entry/result data is reported as excluded, never imputed into the score.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict, deque
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from model.history import load_history
from model.third_place_independent import predict


def norm(value: object) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).strip()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def parse_cutoff(day: str, value: object) -> datetime | None:
    value = norm(value)
    if not re.fullmatch(r"\d{1,2}:\d{2}", value):
        return None
    hour, minute = map(int, value.split(":"))
    return datetime.fromisoformat(f"{day}T{hour:02d}:{minute:02d}:00+09:00")


def parse_entry_boats(entry: dict) -> dict:
    if entry.get("source_kind") == "official_B_program":
        try:
            boats = {int(lane): tuple(values) for lane, values in entry.get("archive_boats", {}).items()}
            if set(boats) == set(range(1, 7)) and all(len(values) == 6 for values in boats.values()):
                return boats
        except (TypeError, ValueError):
            pass
        return {}
    boats = {}
    tables = entry.get("tables") or []
    if not tables or not tables[0]:
        return boats
    for row in tables[0]:
        if len(row) < 8 or norm(row[0]) not in {"1", "2", "3", "4", "5", "6"}:
            continue
        match = re.search(r"(\d{4})\s*/\s*([AB][12])\b", norm(row[2]))
        if not match:
            continue
        try:
            n = float(norm(row[4]).split()[0])
            local = float(norm(row[5]).split()[0])
            motor = float(norm(row[6]).split()[1])
            hull = float(norm(row[7]).split()[1])
        except (IndexError, ValueError):
            continue
        boats[int(norm(row[0]))] = (
            int(match.group(1)), match.group(2), n, local, motor, hull
        )
    return boats


def official_archive_boats(day: str) -> tuple[str, dict]:
    url = f"https://www1.mbrace.or.jp/od2/B/{day[:7].replace('-', '')}/b{day[2:].replace('-', '')}.lzh"
    from model.archives import program, text
    with TemporaryDirectory() as temp:
        path = Path(temp) / "program.lzh"
        with urlopen(url, timeout=30) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("official B program exceeded size limit")
        path.write_bytes(raw)
        programs = program(text(path))
    converted = {}
    for (venue, race), boats in programs.items():
        if set(boats) != set(range(1, 7)):
            continue
        converted[f"{venue:02}-{race:02}"] = {
            str(lane): [values[0], values[2], values[3], values[4], values[5], values[6]]
            for lane, values in boats.items()
        }
    return url, converted


def parse_result(result: dict) -> tuple[int | None, dict[int, float]]:
    if result.get("status") != "confirmed":
        return None, {}
    third = None
    starts = {}
    tables = result.get("tables") or []
    for table in tables:
        if not table:
            continue
        if norm(table[0][0] if table[0] else "") == "着":
            for row in table[1:]:
                if len(row) < 2:
                    continue
                finish = norm(row[0])
                lane = norm(row[1])
                if finish in {"1", "2", "3", "4", "5", "6"} and lane in {"1", "2", "3", "4", "5", "6"}:
                    if finish == "3":
                        third = int(lane)
        if norm(table[0][0] if table[0] else "") == "スタート情報":
            for row in table[1:]:
                if not row:
                    continue
                match = re.search(r"([1-6])\s+\.?([0-9]{1,2})", norm(row[0]))
                if match:
                    starts[int(match.group(1))] = float("0." + match.group(2).zfill(2))
    return third, starts


def result_history(
    result: dict, boats: dict, starts: dict[int, float]
) -> list[tuple[int, int, None, float | None]]:
    if result.get("status") != "confirmed":
        return []
    rows = []
    tables = result.get("tables") or []
    finish_table = next(
        (table for table in tables if table and norm(table[0][0] if table[0] else "") == "着"),
        [],
    )
    for row in finish_table[1:]:
        if len(row) < 3:
            continue
        finish = norm(row[0])
        lane = norm(row[1])
        match = re.search(r"(\d{4})", norm(row[2]))
        if finish not in {"1", "2", "3", "4", "5", "6"} or lane not in {"1", "2", "3", "4", "5", "6"} or not match:
            continue
        lane_i = int(lane)
        rows.append((lane_i, int(finish), None, starts.get(lane_i)))
    return rows


def race_keys(day_root: Path) -> list[tuple[str, dict, datetime | None]]:
    schedule = read_json(day_root / "schedule.json").get("races", {})
    keys = []
    for key, row in schedule.items():
        cutoff = parse_cutoff(day_root.name, row.get("deadline_jst"))
        keys.append((key, row, cutoff))
    return sorted(keys, key=lambda item: (
        item[2] or datetime.max.replace(tzinfo=None), item[0]
    ))


def update_history(history, result: dict, boats: dict, starts: dict[int, float]) -> None:
    rows = result_history(result, boats, starts)
    registrations = {lane: values[0] for lane, values in boats.items()}
    venue = int(result.get("venue", 0) or 0)
    for lane, finish, course, start in rows:
        registration = registrations.get(lane)
        if registration is not None and venue:
            history[(venue, registration)].append((lane, finish, course, start))


def evaluate_day(day_root: Path, history) -> dict:
    day = day_root.name
    rows = []
    counts = defaultdict(int)
    reference_counts = defaultdict(int)
    archive_source = None
    archive_entries = {}
    scheduled_races = race_keys(day_root)
    needs_archive = any(
        not (day_root / "morning_entries" / f"{key}.json").is_file()
        for key, _, _ in scheduled_races
    )
    if needs_archive:
        try:
            archive_source, archive_entries = official_archive_boats(day)
        except Exception as exc:
            archive_source = f"unavailable: {type(exc).__name__}: {exc}"

    for key, schedule_row, cutoff in scheduled_races:
        venue_text, race_text = key.split("-", 1)
        venue, race = int(venue_text), int(race_text)
        entry_path = day_root / "morning_entries" / f"{key}.json"
        result_path = day_root / "results" / f"{key}.json"
        entry = read_json(entry_path)
        if not entry and key in archive_entries:
            entry = {"source": archive_source, "source_kind": "official_B_program", "status": "reference", "archive_boats": archive_entries[key]}
        result = read_json(result_path)
        third, starts = parse_result(result)

        fetched = None
        try:
            fetched = datetime.fromisoformat(entry["fetched_at"])
        except (KeyError, TypeError, ValueError):
            pass
        pre_cutoff = bool(cutoff and fetched and fetched < cutoff)
        boats = parse_entry_boats(entry)
        input_ok = pre_cutoff and len(boats) == 6 and third is not None

        record = {
            "date": day,
            "venue": venue,
            "race": race,
            "cutoff": cutoff.isoformat() if cutoff else None,
            "entry_source": entry.get("source"),
            "entry_fetched_at": entry.get("fetched_at"),
            "result_source": result.get("source"),
            "actual_third": third,
            "pre_cutoff_entry": pre_cutoff,
            "status": "excluded",
            "excluded_reason": None,
        }

        if not entry:
            record["excluded_reason"] = "morning_entry_missing"
        elif (not result or third is None) and len(boats) == 6 and (
            entry.get("source_kind") == "official_B_program" or pre_cutoff
        ):
            prediction = predict(boats, venue, history, preview=None, weather=None)
            record.update({
                "status": "prediction_only",
                "model": prediction.get("model"),
                "decision": prediction.get("decision"),
                "candidate": prediction.get("candidate"),
                "ranked_boats": prediction.get("ranked_boats"),
                "probabilities": prediction.get("probabilities"),
                "history_evidence": prediction.get("evidence"),
                "hit": None,
                "prediction_only": True,
                "prediction_only_reason": "official_result_missing" if not result else "official_third_place_unavailable",
            })
        elif not result:
            record["excluded_reason"] = "official_result_missing"
        elif third is None:
            record["excluded_reason"] = "official_third_place_unavailable"
        elif entry.get("source_kind") == "official_B_program" and len(boats) == 6:
            prediction = predict(boats, venue, history, preview=None, weather=None)
            candidate = prediction.get("candidate")
            decision = prediction.get("decision")
            hit = bool(candidate is not None and candidate == third)
            record.update({
                "status": "reference_only",
                "model": prediction.get("model"),
                "decision": decision,
                "candidate": candidate,
                "ranked_boats": prediction.get("ranked_boats"),
                "probabilities": prediction.get("probabilities"),
                "history_evidence": prediction.get("evidence"),
                "hit": hit,
                "reference_reason": "official B-program has no preserved pre-cutoff fetch timestamp",
            })
            reference_counts["evaluated"] += 1
            reference_counts["candidate_hit"] += int(hit)
            if decision == "watch":
                reference_counts["watch"] += 1
                reference_counts["watch_hit"] += int(hit)
            else:
                reference_counts["skip"] += 1
        elif not pre_cutoff:
            record["excluded_reason"] = "entry_not_before_cutoff"
        elif len(boats) != 6:
            record["excluded_reason"] = "six_boat_entry_parse_failed"
        else:
            prediction = predict(boats, venue, history, preview=None, weather=None)
            candidate = prediction.get("candidate")
            decision = prediction.get("decision")
            hit = bool(candidate is not None and candidate == third)
            record.update({
                "status": "evaluated",
                "model": prediction.get("model"),
                "decision": decision,
                "candidate": candidate,
                "ranked_boats": prediction.get("ranked_boats"),
                "probabilities": prediction.get("probabilities"),
                "history_evidence": prediction.get("evidence"),
                "hit": hit,
            })
            counts["evaluated"] += 1
            counts["candidate_hit"] += int(hit)
            counts["candidate_hit_any_decision"] += int(hit)
            if decision == "watch":
                counts["watch"] += 1
                counts["watch_hit"] += int(hit)
            else:
                counts["skip"] += 1
        if record["status"] == "excluded":
            counts["excluded"] += 1
            counts[f"excluded_{record['excluded_reason']}"] += 1
        rows.append(record)

        # The result is appended only after the prediction, preventing
        # same-race leakage.  The course is intentionally None because the
        # archived result page exposes frame and start, but not actual entry
        # course; the model's course-specific component then falls back.
        if result and boats:
            update_history(history, result, boats, starts)

    evaluated = counts["evaluated"]
    watch = counts["watch"]
    reference_evaluated = reference_counts["evaluated"]
    reference_watch = reference_counts["watch"]
    return {
        "date": day,
        "mode": "walk_forward_entry_only",
        "source_policy": {
            "entry": "official morning_entries snapshot",
            "result": "official saved result page",
            "odds_used": False,
            "five_way_used": False,
            "same_race_leakage": False,
            "course_field": "not imputed; unavailable in archived result schema",
        },
        "metrics": {
            "evaluated_races": evaluated,
            "excluded_races": counts["excluded"],
            "watch_predictions": watch,
            "candidate_hit_rate_pct": round(100 * counts["candidate_hit"] / evaluated, 2) if evaluated else None,
            "watch_hit_rate_pct": round(100 * counts["watch_hit"] / watch, 2) if watch else None,
            "candidate_hits": counts["candidate_hit"],
            "watch_hits": counts["watch_hit"],
        },
        "reference_metrics": {
            "evaluated_races": reference_evaluated,
            "watch_predictions": reference_watch,
            "candidate_hit_rate_pct": round(100 * reference_counts["candidate_hit"] / reference_evaluated, 2) if reference_evaluated else None,
            "watch_hit_rate_pct": round(100 * reference_counts["watch_hit"] / reference_watch, 2) if reference_watch else None,
            "candidate_hits": reference_counts["candidate_hit"],
            "watch_hits": reference_counts["watch_hit"],
            "archive_source": archive_source,
        },
        "exclusion_counts": {
            key.removeprefix("excluded_"): value
            for key, value in counts.items() if key.startswith("excluded_")
        },
        "races": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--start", default="2026-12-01")
    parser.add_argument("--end", default="2026-12-23")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Load the frozen pre-period seed; then append each official race result
    # in chronological order.  No future-day result enters a prediction.
    _, history = load_history(None)
    days = sorted(
        path for path in args.data_root.iterdir()
        if path.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.name)
        and args.start <= path.name <= args.end
    )
    reports = [evaluate_day(day, history) for day in days]
    evaluated = sum(item["metrics"]["evaluated_races"] for item in reports)
    excluded = sum(item["metrics"]["excluded_races"] for item in reports)
    candidate_hits = sum(item["metrics"]["candidate_hits"] for item in reports)
    watch = sum(item["metrics"]["watch_predictions"] for item in reports)
    watch_hits = sum(item["metrics"]["watch_hits"] for item in reports)
    reference_evaluated = sum(item["reference_metrics"]["evaluated_races"] for item in reports)
    reference_candidate_hits = sum(item["reference_metrics"]["candidate_hits"] for item in reports)
    reference_watch = sum(item["reference_metrics"]["watch_predictions"] for item in reports)
    reference_watch_hits = sum(item["reference_metrics"]["watch_hits"] for item in reports)
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "start": args.start,
        "end": args.end,
        "model": "exact-third-independent-v1",
        "backtest_mode": "walk_forward_entry_only",
        "official_source_required": True,
        "metrics": {
            "evaluated_races": evaluated,
            "excluded_races": excluded,
            "candidate_hit_rate_pct": round(100 * candidate_hits / evaluated, 2) if evaluated else None,
            "watch_predictions": watch,
            "watch_hit_rate_pct": round(100 * watch_hits / watch, 2) if watch else None,
            "candidate_hits": candidate_hits,
            "watch_hits": watch_hits,
        },
        "reference_metrics": {
            "evaluated_races": reference_evaluated,
            "candidate_hit_rate_pct": round(100 * reference_candidate_hits / reference_evaluated, 2) if reference_evaluated else None,
            "watch_predictions": reference_watch,
            "watch_hit_rate_pct": round(100 * reference_watch_hits / reference_watch, 2) if reference_watch else None,
            "candidate_hits": reference_candidate_hits,
            "watch_hits": reference_watch_hits,
            "not_in_formal_denominator": True,
        },
        "days": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
