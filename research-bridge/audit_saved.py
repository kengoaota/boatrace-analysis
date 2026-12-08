"""Read saved model outputs and reconcile them with official results."""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from itertools import permutations
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import unicodedata
from urllib.parse import parse_qs, urlsplit

import numpy as np

from model.runtime import JST
from scripts.research_shadow import parse_results

ORDERS = np.array(list(permutations(range(1, 7), 3)))
METHODS = (
    "A_current14", "B_skill_course", "C_exhibition", "D_equipment", "E_venue",
    "F_recent_form", "G_independent_positions", "H_ensemble", "I_direct_trio",
    "Q", "T1", "T2", "T3", "U", "V",
)


def read(path):
    return json.loads(path.read_text())


def canonical(value):
    return unicodedata.normalize("NFKC", str(value)).strip()


def stamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("timestamp lacks timezone")
    return parsed.astimezone(JST)


def selection(row, key, cut, model, day):
    if row["model"] != model or row["key"] != key or stamp(row["cutoff"]) != cut:
        raise ValueError("output key/cutoff mismatch")
    calculated = stamp(row["calculated_at"])
    if not (stamp(row["entry_fetched_at"]) <= calculated < cut) or calculated.date() != day:
        raise ValueError("entry/forecast timestamp")
    exhibition = row.get("exhibition_fetched_at")
    if exhibition is not None and not stamp(exhibition) <= calculated:
        raise ValueError("exhibition timestamp")
    if model in ("D_equipment", "E_venue"):
        if row.get("history_status") != "not_required" or row.get("history_through") is not None:
            raise ValueError("unexpected history for entry-only model")
    elif exhibition is None or date.fromisoformat(row["history_through"]) >= day:
        raise ValueError("exhibition absent or current/future history")
    if not re.fullmatch(r"[0-9a-f]{40}", row["source_sha"]):
        raise ValueError("missing source provenance")
    q = np.asarray(row["probabilities"], dtype=float)
    if q.shape != (120,) or np.any(~np.isfinite(q)) or np.any(q < 0) or not np.isclose(q.sum(), 1):
        raise ValueError("probability shape/normalization")
    pick = tuple(int(i) for i in ORDERS[q.argmax()])
    if row["trifecta"] != "-".join(map(str, pick)):
        raise ValueError("top probability and saved bet differ")
    return pick, calculated


def result(src, key, cut):
    p = src / "results" / f"{key}.json"
    if not p.is_file():
        return None
    raw = read(p)
    if raw.get("status") != "confirmed":
        return None
    origin = urlsplit(raw.get("source", ""))
    args = parse_qs(origin.query)
    if (origin.hostname != "www.boatrace.jp" or not origin.path.endswith("/raceresult")
            or args.get("hd") != [cut.strftime("%Y%m%d")]
            or args.get("jcd") != [key[:2]] or args.get("rno") != [str(int(key[-2:]))]):
        return None
    if (int(raw["venue"]), int(raw["race"])) != tuple(map(int, key.split("-"))) or stamp(raw["fetched_at"]) < cut:
        return None
    parsed = parse_results(raw)
    if parsed is None:
        return None
    actual = tuple(sorted(parsed, key=lambda lane: parsed[lane][1])[:3])
    payouts = {kind: {} for kind in ("3連単", "3連複")}
    for table in raw["tables"]:
        kind = None
        for cells in table:
            if len(cells) < 3:
                continue
            label, combo, yen = map(canonical, cells[:3])
            kind = label or kind
            if kind in payouts and combo and yen:
                digits = tuple(map(int, re.findall("[1-6]", combo)))
                money = re.search(r"[\d,]+", yen)
                if len(digits) == 3 and money:
                    payouts[kind][digits] = int(money[0].replace(",", ""))
    if set(payouts["3連単"]) != {actual} or set(payouts["3連複"]) != {tuple(sorted(actual))}:
        return None
    return actual, next(iter(payouts["3連単"].values())), next(iter(payouts["3連複"].values()))


def validate_fixed(row, key, cut, day, official, stats):
    try:
        calculated = stamp(row["calculated_at"])
        odds = row["odds_at"]
        if (row["key"] != key or stamp(row["cutoff"]) != cut or not stamp(row["entry_at"]) <= calculated < cut
                or row["history_through"] != str(day - timedelta(days=1))
                or row["history_status"] != "verified_saved_history" or set(odds) != {"odds3f", "odds3t"}
                or any(not cut - timedelta(minutes=20) <= stamp(t) <= calculated for t in odds.values())
                or row["status"] != "saved" or row["order_kind"] != "conditional_market_reference"
                or row["history_state_sha"] != "07b81b50d27ecf7f2b0218c803404161467f7893"):
            raise ValueError("fixed cutoff, identity or prior history")
        picks = tuple(map(int, row["trio"].split("-")))
        if len(picks) != 3 or len(set(picks)) != 3 or not set(picks) <= set(range(1, 7)):
            raise ValueError("fixed trio")
    except (KeyError, ValueError, TypeError):
        stats["invalid"] += 1
        return
    stats["precutoff_verified"] += 1
    original = row.get("original_rule_pass") is True
    if original:
        stats["original_rule_pass"] += 1
    if official is None:
        return
    actual, _, paid = official
    hit = set(picks) == set(actual)
    stats["settled_all_references"] += 1
    stats["trio_hits_all_references"] += int(hit)
    stats["trio_payout_all_references"] += paid if hit else 0
    if original:
        stats["settled_original_rule"] += 1
        stats["trio_hits_original_rule"] += int(hit)
        stats["trio_payout_original_rule"] += paid if hit else 0


def audit(day, source, predictions, fixed):
    schedule = read(source / "schedule.json")["races"]
    outputs = {model: Counter() for model in METHODS}
    fixed_verified = Counter()
    for key, spec in schedule.items():
        cut = datetime.fromisoformat(f"{day}T{spec['deadline_jst']}:00+09:00")
        official = result(source, key, cut)
        path = fixed / "predictions" / key / f"{cut:%H%M}.json"
        if path.is_file():
            validate_fixed(read(path), key, cut, day, official, fixed_verified)
        for model, stats in outputs.items():
            path = predictions / "predictions" / key / cut.strftime("%H%M") / f"{model}.json"
            if not path.is_file():
                stats["missing_output"] += 1
                continue
            row = read(path)
            try:
                pick, _ = selection(row, key, cut, model, day)
            except (KeyError, ValueError, TypeError) as error:
                stats[f"invalid: {str(error)}"] += 1
                continue
            history_valid = model in ("D_equipment", "E_venue") or (
                row.get("history_status") == "verified_prior_day" and row["history_through"] == str(day - timedelta(days=1)))
            if row.get("status") != "saved" or not history_valid:
                stats["coverage_limited_reference"] += 1
                continue
            stats["precutoff_verified"] += 1
            if official is None:
                stats["result_missing_or_nonstandard"] += 1
                continue
            actual, paid, trio_paid = official
            overlap = len(set(pick) & set(actual))
            stats["settled"] += 1
            stats["exact_2"] += int(overlap == 2)
            stats["all_3"] += int(overlap == 3)
            stats["lane1_first"] += int(pick[0] == 1)
            stats["actual_lane1_first"] += int(actual[0] == 1)
            for i in range(3):
                stats[f"position_{i+1}"] += int(pick[i] == actual[i])
            stats["trifecta_hits"] += int(pick == actual)
            stats["trifecta_payout"] += paid if pick == actual else 0
            stats["trio_payout"] += trio_paid if overlap == 3 else 0
    fixed_output = read(fixed / "latest.json")
    fixed_counts = dict(Counter(r.get("status") for r in fixed_output["races"]))
    return {"day": str(day), "schedule_races": len(schedule), "models": outputs,
            "fixed_saved_status": fixed_counts, "fixed_verified": fixed_verified, "fixed_history_through": fixed_output["history_through"],
            "I_output": "I direct trio is present in archive; no ordered or timestamped I output in this snapshot."}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def verify(root):
    all_files = read(root / "generation.json")["files"]
    if not all_files:
        raise ValueError("Empty generation")
    for file, checksum in all_files.items():
        path = root / file
        if digest(path) != checksum:
            raise ValueError(f"Invalid checksum: {file}")
        read(path)


def main():
    day, source, preds, fixed, old, out = sys.argv[1:]
    day = date.fromisoformat(day)
    out = Path(out)
    latest = audit(day, Path(source) / str(day), Path(preds) / str(day), Path(fixed) / str(day))
    recovery = read(out / str(day) / "manifest.json")
    if recovery["source_error"] or recovery["unresolved_exhibition_missing"]:
        latest["unresolved"] = recovery["missing"]
    latest["exhibition_coverage"] = recovery["exhibition_coverage"] | {
        "entry_identity_missing": sum(v.get("entry_missing", 0) for v in recovery["venues"].values())
    }
    latest["verified_actual_course"] = recovery["verified_actual_course"]
    prior = read(Path(old))
    latest["prior_recovery"] = {k: prior[k] for k in ("date", "exhibition_coverage", "verified_actual_course")}
    dump(out / "audit.json", latest)
    dump(out / "generation.json", {
        "schema": 1, "signature": os.environ["BRIDGE_SIGNATURE"], "run_id": os.environ["GITHUB_RUN_ID"],
        "source_commit": os.environ["GITHUB_SHA"], "parent_generation": os.environ.get("BRIDGE_PARENT") or None,
        "inputs": json.loads(os.environ["BRIDGE_INPUTS"]),
        "files": {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*.json"))},
    })
    verify(out)
    print(json.dumps({k: v for k, v in latest.items() if k != "unresolved"}, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(Path(sys.argv[2]))
    else:
        main()
