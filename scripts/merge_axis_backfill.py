"""Merge independently backfilled axis sidecars into the historical X20 index."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--day", required=True)
    args = parser.parse_args()

    root = args.out / args.day
    index_path = root / "x20_latest.json"
    index = read_json(index_path)
    races = index.get("races")
    if not isinstance(races, list):
        return 0

    merged = 0
    axis_count = 0
    for row in races:
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        cutoff = row.get("cutoff")
        if not isinstance(key, str) or not isinstance(cutoff, str):
            continue
        try:
            rev = datetime.fromisoformat(cutoff).strftime("%H%M")
        except ValueError:
            continue
        side = read_json(root / "axis_predictions" / key / rev / "axis.json")
        if side.get("key") != key or side.get("cutoff") != cutoff:
            # Official cutoff metadata may be corrected by one minute.
            candidates = sorted(
                (root / "axis_predictions" / key).glob("*/axis.json")
            )
            side = {}
            for candidate in candidates:
                probe = read_json(candidate)
                try:
                    delta = abs(
                        datetime.fromisoformat(str(probe["cutoff"]))
                        - datetime.fromisoformat(cutoff)
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                # Entry-card deadlines can precede the later official schedule
                # correction by a few minutes. Accept only an earlier, same-race
                # sidecar within a bounded window and keep the index cutoff intact.
                try:
                    probe_cutoff = datetime.fromisoformat(str(probe["cutoff"]))
                    row_cutoff = datetime.fromisoformat(cutoff)
                    calculated = datetime.fromisoformat(str(probe["calculated_at"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if (
                    probe.get("key") == key
                    and probe_cutoff <= row_cutoff
                    and row_cutoff - probe_cutoff <= timedelta(minutes=10)
                    and calculated < probe_cutoff
                ):
                    side = probe
                    break
        if side.get("key") != key:
            continue
        changed = False
        if side.get("cutoff") != cutoff:
            row["cutoff"] = side["cutoff"]
            changed = True
        for name in ("production_fixed_axis", "production_axis8", "exclusion", "exclusion24"):
            if side.get(name) is not None and row.get(name) is None:
                row[name] = side[name]
                changed = True
        if changed:
            row["axis_saved_independently"] = True
            merged += 1
        if row.get("production_fixed_axis") is not None:
            axis_count += 1

    if merged == 0:
        print("Axis index merge: no changes")
        return 0

    fixed = index.get("fixed_axis_coverage")
    if isinstance(fixed, dict):
        fixed["saved"] = axis_count
        fixed["axis_saved_independently"] = merged
    fd, tmp = tempfile.mkstemp(dir=root, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        os.replace(tmp, index_path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f"Axis index merge: merged={merged} saved={axis_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
