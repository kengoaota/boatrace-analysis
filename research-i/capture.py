"""Capture I research forecasts, or verify the entry point on archived snapshot times."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from inference import TRIOS, from_live_features, probabilities


def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def verified(root, manifest, name):
    p = root / name
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest["files"][name]:
        raise ValueError(f"Input checksum differs: {name}")
    return p


def run(args):
    sys.path.insert(0, str(args.code.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    from independent_live_features import build, indices
    from model.preview_policy import select_preview
    from model.runtime import JST
    from scripts.independent_live import append_history
    from scripts.research_shadow import entry, put, records

    clock = lambda: datetime.now(JST)
    today = clock().date()
    if (args.replay and args.day >= today) or (not args.replay and args.day != today):
        raise ValueError("Replay requires a closed day and live capture requires the current day")
    if args.replay and args.references is None:
        raise ValueError("Replay requires authenticated reference snapshot times")
    trained = read(verified(args.model, read(args.model / "manifest.json"), "weights.json"))
    weights = np.array(trained["coefficients"])
    if trained["model"] != "I_direct_trio" or date.fromisoformat(trained["training_through"]) >= args.day:
        raise ValueError("Invalid model or forecast date")
    state_meta = read(args.shared / "manifest.json")
    base = date.fromisoformat(state_meta["history_through"])
    if base >= args.day:
        raise ValueError("Shared state includes same-day or later results")
    state_path = verified(args.shared, state_meta, "history.json.gz")
    root = args.live / str(args.day)
    schedule = read(root / "schedule.json").get("races", {})
    if not schedule:
        raise ValueError("Pinned race schedule is missing")
    diagnostics = Counter()
    rows = []
    for key, info in sorted(schedule.items()):
        cut = datetime.fromisoformat(f"{args.day}T{info['deadline_jst']}:00+09:00")
        rev = cut.strftime("%H%M")
        if args.replay:
            reference = read(args.references / str(args.day) / "predictions" / key / rev / "A_current14.json")
            if reference.get("status") != "saved" or reference.get("history_status") != "verified_prior_day":
                diagnostics["no_verified_reference"] += 1
                continue
            as_of = datetime.fromisoformat(reference["calculated_at"])
            if datetime.fromisoformat(reference["cutoff"]) != cut or not as_of < cut:
                raise ValueError(f"Archived reference timing mismatch {key}")
        else:
            as_of = clock()
            if info.get("status") != "scheduled" or not cut - timedelta(minutes=20) <= as_of < cut:
                diagnostics["outside_capture_window"] += 1
                continue
        # Only historical supplement sources already retrieved at the replay/capture
        # instant may extend the frozen state. Every result still has to precede as_of.
        d = base + timedelta(days=1)
        while d < args.day:
            hist = read(args.recovered / str(d) / "history.json")
            if hist:
                received = datetime.fromisoformat(hist["retrieved_at"])
                if received.tzinfo is None or received > as_of:
                    break
            d += timedelta(days=1)
        if d < args.day:
            diagnostics["historical_supplement_arrived_after_snapshot"] += 1
            continue
        # Prior results are individually checked against this snapshot time.
        with gzip.open(state_path, "rt", encoding="utf-8") as stream:
            state = json.load(stream)
        coverage = append_history(state, base, args.live, args.day, as_of, args.recovered)
        if any(any(c[name] for name in ("result_missing", "entry_missing", "exhibition_missing", "payout_missing"))
               for c in coverage.values()):
            diagnostics["prior_history_incomplete"] += 1
            continue
        history = indices(state)
        rr = records(root, key, rev)
        boats, card = entry(root, key, rr, as_of)
        preview = select_preview(rr, cut, as_of)
        if not boats or not preview:
            diagnostics["missing_timed_inputs"] += 1
            continue
        times = [float(b["exhibition_time"]) for b in sorted(preview["preview"]["boats"], key=lambda b: int(b["boat"]))]
        venue = int(key.split("-")[0])
        features = from_live_features(build(boats, venue, times, history, args.day.toordinal()))
        q = probabilities(features[None, :, :], weights)[0]
        actual_clock = clock()
        if not args.replay and actual_clock >= cut:
            diagnostics["calculation_crossed_cutoff"] += 1
            continue
        best = int(q.argmax())
        row = {"model": "I_direct_trio", "race": key, "cutoff": cut.isoformat(), "research_only": True,
               "virtual_only": True, "retrospective": args.replay, "calculated_at": actual_clock.isoformat(),
               "source_available_by": as_of.isoformat(), "entry_fetched_at": card["fetched_at"],
               "exhibition_fetched_at": preview["fetched_at"], "history_through": str(args.day - timedelta(days=1)),
               "trio": "-".join(str(x + 1) for x in TRIOS[best]), "trio_probability": float(q[best]),
               "probabilities": q.tolist(), "weights_sha256": hashlib.sha256((args.model / "weights.json").read_bytes()).hexdigest()}
        if not args.replay:
            put(args.output / str(args.day) / "forecasts" / key / f"{rev}.json", row, immutable=True)
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"day": str(args.day), "retrospective": args.replay, "scheduled": len(schedule),
              "verified_outputs": len(rows), "rejections": dict(diagnostics)}
    if args.replay:
        (args.output / "replay.json").write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output / "capture-summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--day", required=True, type=date.fromisoformat)
    for name in ("code", "model", "shared", "live", "recovered", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--replay", action="store_true")
    run(p.parse_args())
