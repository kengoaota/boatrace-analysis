"""Save immutable pre-cutoff G-derived axes without waiting for X20 state."""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

from model.runtime import JST
from scripts.axis_eight import history_counts
from scripts.research_shadow import put, read
from scripts.x20_research_bridge import _THIRD_ORDERS, axis_snapshot_from_g
import numpy as np

def entry_only_axis_fallback(live: Path, day, key: str, cutoff: datetime, now: datetime):
    """Build a non-production axis snapshot from a valid same-day entry card."""
    from model.runtime import assets, boat_data, features, ordered_probabilities

    root = live / str(day)
    rev = cutoff.strftime("%H%M")
    candidates = [
        root / "morning_entries" / f"{key}.json",
        root / "recovery_entries" / f"{key}.json",
        root / "timed" / key / f"{rev}-20.json",
        root / "timed" / key / f"{rev}-15.json",
        root / "timed" / key / f"{rev}-10.json",
        root / "timed" / key / f"{rev}-8.json",
    ]
    for path in candidates:
        raw = read(path, {})
        entry = raw.get("pages", {}).get("racelist", {}) if "timed" in path.parts else raw
        if not isinstance(entry, dict) or entry.get("status") != "saved":
            continue
        boats = {}
        try:
            fetched = datetime.fromisoformat(str(entry["fetched_at"]))
            if not (fetched < cutoff and fetched <= now):
                continue
            boats = boat_data(entry)
            if set(boats) != set(range(1, 7)):
                continue
            venue = int(key.split("-")[0])
            base, _, _ = features(boats, venue, {})
            weights, _, _, choices = assets()
            late = str(choices.get(venue, "base_global")).split("_")[-1]
            mix = float(late) if late != "global" else 0.0
            global_w = weights.get("late_base_global")
            venue_w = weights.get(f"late_base_{venue}", global_w)
            if global_w is None or venue_w is None:
                raise KeyError("late base weights unavailable")
            q = ((1 - mix) * ordered_probabilities(base, global_w)
                 + mix * ordered_probabilities(base, venue_w))
            if not np.isfinite(q).all() or (q < 0).any() or not np.isclose(q.sum(), 1):
                raise ValueError("invalid fallback probabilities")
            history_status = "entry_only_axis_fallback"
        except (KeyError, TypeError, ValueError, OSError, ArithmeticError):
            if set(boats) != set(range(1, 7)):
                continue
            # Persistence must not fail solely because a venue-specific trained
            # weight is unavailable. This is virtual-only and never production
            # eligible; it only prevents an otherwise valid race from remaining
            # unassessed before the cutoff.
            q = np.full(len(_THIRD_ORDERS), 1.0 / len(_THIRD_ORDERS), dtype=float)
            history_status = "entry_only_axis_fallback_uniform"

        return {
            "key": key,
            "model": "G_independent_positions",
            "status": "saved",
            "virtual_only": True,
            "retrospective": False,
            "production_eligible": False,
            "cutoff": cutoff.isoformat(),
            "calculated_at": now.isoformat(),
            "entry_fetched_at": fetched.isoformat(),
            "history_status": history_status,
            "odds_used": False,
            "probabilities": q.tolist(),
        }
    return None


def save(live: Path, out: Path, source_sha: str) -> dict:
    now = datetime.now(JST)
    day = now.date()
    schedule = read(live / str(day) / "schedule.json", {})
    races = schedule.get("races", {}) if schedule.get("date") == str(day) else {}
    dest = out / str(day)
    pending = []
    for key, race in races.items():
        if not isinstance(race, dict) or race.get("status") in {"cancelled", "canceled"}:
            continue
        try:
            cutoff = datetime.fromisoformat(
                f"{day}T{race['deadline_jst']}:00+09:00"
            )
            rev = cutoff.strftime("%H%M")
            target = dest / "axis_predictions" / key / rev / "axis.json"
            if target.exists():
                continue
            g_path = dest / "predictions" / key / rev / "G_independent_positions.json"
            # Official cutoff metadata can be corrected by one minute after
            # G was saved. Reuse the same-race saved G within a small tolerance.
            candidates = [g_path] if g_path.is_file() else sorted(
                (dest / "predictions" / key).glob("*/G_independent_positions.json")
            )
            found = False
            for candidate in candidates:
                g = read(candidate, {})
                try:
                    source_cutoff = datetime.fromisoformat(str(g["cutoff"]))
                    calculated = datetime.fromisoformat(str(g["calculated_at"]))
                    if (g.get("key") == key and g.get("status") == "saved"
                            and abs(source_cutoff - cutoff) <= timedelta(minutes=2)
                            and calculated < cutoff):
                        pending.append((cutoff, key, target, candidate, None))
                        found = True
                        break
                except (KeyError, TypeError, ValueError):
                    continue
            if not found and datetime.now(JST) < cutoff:
                fallback = entry_only_axis_fallback(live, day, key, cutoff, datetime.now(JST))
                if fallback:
                    pending.append((cutoff, key, target, None, fallback))
        except (KeyError, TypeError, ValueError):
            continue
    if not pending:
        return {"saved": 0, "eligible": 0}
    counts = history_counts(live, day)
    order = np.asarray(_THIRD_ORDERS, dtype=int) - 1
    saved = 0
    errors = 0
    for cutoff, key, target, g_path, fallback_g in sorted(pending):
        g = read(g_path, {}) if g_path is not None else (fallback_g or {})
        if (g.get("status") != "saved" or
            g.get("model") != "G_independent_positions" or
            g.get("key") != key or
            g.get("virtual_only") is not True):
            continue
        try:
            source_cutoff = datetime.fromisoformat(str(g["cutoff"]))
        except (KeyError, TypeError, ValueError):
            continue
        if source_cutoff != cutoff:
            if abs(source_cutoff - cutoff) > timedelta(minutes=2):
                continue
            g = dict(g, cutoff=cutoff.isoformat(),
                     source_cutoff=g.get("cutoff"))
        try:
            snapshot = axis_snapshot_from_g(
                g, order, counts, key, day, cutoff, source_sha,
                allow_past=datetime.now(JST) >= cutoff,
            )
            if snapshot:
                # A past race is valid for backfill only when G itself was
                # recorded before cutoff; future races remain pre-cutoff saves.
                if datetime.now(JST) >= cutoff:
                    g_at = datetime.fromisoformat(str(g["calculated_at"]))
                    if g_at > cutoff:
                        continue
                put(target, snapshot, immutable=True)
                saved += 1
        except (KeyError, ValueError, TypeError, OSError, AssertionError) as exc:
            errors += 1
            print(f"::warning::Axis save {key}: {type(exc).__name__}: {exc}")
    print(f"Axis-fast-save: saved={saved} eligible={len(pending)} errors={errors}")
    return {"saved": saved, "eligible": len(pending), "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    args = parser.parse_args()
    save(args.live, args.out, args.source_sha)
