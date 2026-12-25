"""Audit that saved forecast values stay immutable after their cutoff.

The live branch contains several independent prediction products.  This audit
records a per-method fingerprint before cutoff and compares it after results
are collected.  Timestamps, odds and source metadata are deliberately omitted
from the fingerprint; prediction values and probabilities are not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
KEY_RE = re.compile(r"^[0-9]{2}-[0-9]{2}$")
PREDICTION_DIRS = {
    "exacta_reference",
    "flexible_market_trifecta",
    "comparison_weather_free",
    "exacta_exclusion5",
    "prediction_timed",
    "axis_predictions",
    "predictions",
    "x20_predictions",
}
DROP_KEYS = {
    "calculated_at", "recorded_at", "updated_at", "created_at", "fetched_at",
    "entry_at", "exhibition_at", "odds_at", "publisher_at", "source_odds_at",
    "source_publisher_at", "source_slot", "source_kind", "source_sha",
    "source_cutoff", "history_through", "history_status", "status", "reason",
    "display_enabled", "retrospective", "virtual_only", "production_eligible",
    "policy", "model", "version", "date", "cutoff", "key", "venue", "race",
}


def read_json(path: Path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def parse_time(value):
    try:
        result = datetime.fromisoformat(str(value))
        if result.tzinfo is None:
            return None
        return result.astimezone(JST)
    except (TypeError, ValueError, OverflowError):
        return None


def canonical(value, key=""):
    """Keep model outputs while removing mutable acquisition metadata."""
    if isinstance(value, dict):
        return {
            k: canonical(v, k)
            for k, v in sorted(value.items())
            if k not in DROP_KEYS and "odds" not in k.lower()
            and not k.endswith("_at") and not k.endswith("_timestamp")
        }
    if isinstance(value, list):
        return [canonical(v, key) for v in value]
    if isinstance(value, float):
        return round(value, 12)
    return value


def fingerprint(value):
    payload = json.dumps(canonical(value), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def find_cutoff(record, day, path):
    value = parse_time(record.get("cutoff"))
    if value:
        return value
    for part in path.parts:
        if KEY_RE.fullmatch(part):
            continue
        if re.fullmatch(r"[0-9]{4}", part):
            try:
                return datetime.fromisoformat(f"{day}T{part[:2]}:{part[2:]}:00+09:00")
            except ValueError:
                pass
    return None


def find_key(record, path):
    if KEY_RE.fullmatch(str(record.get("key", ""))):
        return record["key"]
    for part in path.parts:
        if KEY_RE.fullmatch(part):
            return part
    return None


def source_records(root: Path, day: str):
    day_root = root / day
    if not day_root.is_dir():
        return []
    rows = []
    for path in sorted(day_root.rglob("*.json")):
        rel = path.relative_to(day_root)
        if not rel.parts or rel.parts[0] not in PREDICTION_DIRS:
            continue
        record = read_json(path)
        if not record:
            continue
        key = find_key(record, rel)
        cutoff = find_cutoff(record, day, rel)
        if not key or not cutoff:
            continue
        method_values = record.get("methods")
        methods = method_values if isinstance(method_values, dict) else {"_record": record}
        for method, value in methods.items():
            if not isinstance(value, dict):
                continue
            calculated = parse_time(value.get("calculated_at") or record.get("calculated_at"))
            if not calculated:
                continue
            record_id = f"{rel.as_posix()}#{method}"
            rows.append({
                "id": record_id,
                "path": rel.as_posix(),
                "key": key,
                "method": method,
                "cutoff": cutoff.isoformat(),
                "calculated_at": calculated.isoformat(),
                "fingerprint": fingerprint(value),
            })
    return rows


def result_state(root: Path, day: str, key: str):
    result = read_json(root / day / "results" / f"{key}.json") or {}
    return result.get("status") if result.get("status") in {"confirmed", "cancelled"} else None


def audit_day(root: Path, day: str, previous: dict, now):
    current = source_records(root, day)
    old = previous.get("records", {}) if isinstance(previous, dict) else {}
    records = {}
    errors = []
    warnings = []
    new_count = 0
    for row in current:
        result = result_state(root, day, row["key"])
        row["result_status"] = result
        cutoff = parse_time(row["cutoff"])
        calculated = parse_time(row["calculated_at"])
        if cutoff and calculated and calculated >= cutoff:
            errors.append({"type": "late_prediction", "id": row["id"],
                           "calculated_at": row["calculated_at"], "cutoff": row["cutoff"]})
        prior = old.get(row["id"]) if isinstance(old, dict) else None
        baseline = (prior or {}).get("baseline_fingerprint") or (prior or {}).get("fingerprint")
        current_fingerprint = row["fingerprint"]
        if baseline and baseline != current_fingerprint:
            errors.append({"type": "prediction_changed", "id": row["id"],
                           "before": baseline, "after": current_fingerprint})
            # Keep the original baseline permanently.  A later audit must not
            # erase evidence of a post-save mutation by treating the changed
            # value as the new baseline.
            row["baseline_fingerprint"] = baseline
            row["current_fingerprint"] = current_fingerprint
            row["fingerprint"] = baseline
        elif not prior:
            new_count += 1
            row["first_seen_at"] = now.isoformat()
            if result or (cutoff and cutoff < now):
                warnings.append({"type": "baseline_created_after_cutoff", "id": row["id"],
                                 "result_status": result})
        else:
            row["first_seen_at"] = prior.get("first_seen_at")
        records[row["id"]] = row
    report = {
        "schema": "prediction-integrity-v1",
        "date": day,
        "checked_at": now.isoformat(),
        "source": "boatrace-live",
        "record_count": len(records),
        "new_baselines": new_count,
        "changed_count": sum(x.get("type") == "prediction_changed" for x in errors),
        "late_count": sum(x.get("type") == "late_prediction" for x in errors),
        "errors": errors,
        "warnings": warnings,
        "records": records,
        "status": "FAIL" if errors else "PASS",
    }
    return report


def self_test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp:
        base = Path(temp)
        root = base / "live"
        day = "2026-12-25"
        path = root / day / "exacta_reference" / "01-01" / "1200.json"
        payload = {
            "key": "01-01", "cutoff": f"{day}T12:00:00+09:00",
            "methods": {"exacta_market": {
                "calculated_at": f"{day}T11:55:00+09:00",
                "ranked": [{"combination": "1-2"}],
            }},
        }
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        now = datetime.fromisoformat(f"{day}T13:00:00+09:00")
        first = audit_day(root, day, {}, now)
        assert first["status"] == "PASS"
        second = audit_day(root, day, first, now)
        assert second["status"] == "PASS"
        payload["methods"]["exacta_market"]["ranked"][0]["combination"] = "2-1"
        path.write_text(json.dumps(payload), encoding="utf-8")
        third = audit_day(root, day, second, now)
        assert third["status"] == "FAIL"
        fourth = audit_day(root, day, third, now)
        assert fourth["status"] == "FAIL"
    print("prediction integrity audit self-test passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-root", type=Path)
    parser.add_argument("--previous-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--days", help="comma-separated JST dates")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not all((args.live_root, args.previous_dir, args.output_dir, args.days)):
        parser.error("--live-root, --previous-dir, --output-dir and --days are required")
    now = datetime.now(JST)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    summaries = []
    for day in dict.fromkeys(x.strip() for x in args.days.split(",") if x.strip()):
        previous = read_json(args.previous_dir / f"{day}.json") or {}
        report = audit_day(args.live_root, day, previous, now)
        (args.output_dir / f"{day}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        failed |= report["status"] == "FAIL"
        summaries.append({k: report[k] for k in ("date", "status", "record_count", "new_baselines", "changed_count", "late_count")})
    print(json.dumps({"schema": "prediction-integrity-v1", "summaries": summaries}, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
