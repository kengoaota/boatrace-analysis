"""One local collector, a bounded handoff, and JST guards for delayed Actions runs."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
NIGHT_CRON = "10 14 * * *"
ROOT = Path(__file__).resolve().parents[1]
STALE_SECONDS = 150  # Local heartbeat every 45s. Do not use git commit time.
HANDOFF_SECONDS = (720, 180)


def now():
    return datetime.now(JST)


def select_mode(at, event, cron, mode):
    """Use the actual clock, not a queued trigger's historical label."""
    if event == "workflow_dispatch" and mode in ("once", "legacy"):
        return mode
    if 3 <= at.hour < 23:
        return "live"
    if event == "schedule" and cron == NIGHT_CRON and (at.hour == 23 or at.hour < 3):
        return "recovery"
    return "skip"


def read(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def deadlines(races, at):
    for row in races.values():
        if row.get("status") != "scheduled":
            continue
        try:
            yield datetime.strptime(row["deadline_jst"], "%H:%M").replace(
                year=at.year, month=at.month, day=at.day, tzinfo=JST)
        except (TypeError, ValueError, KeyError):
            continue


def session_end(start, races):
    """Prefer a handoff away from the next actual 8/10/15-minute snapshots."""
    close = start.replace(hour=23, minute=0, second=0, microsecond=0)
    limit = min(start + timedelta(minutes=300), close)
    if limit == close:
        return limit
    slots = [(d - timedelta(minutes=n), weight) for d in deadlines(races, start)
             for n, weight in ((8, 6), (10, 5), (15, 3), (20, 1))]
    # Allow time for the final flush and the next runner's preflight.
    def cost(end):
        return sum(w for t, w in slots if -55 <= (t-end).total_seconds() < 100)
    return min((limit - timedelta(minutes=m) for m in range(46)), key=cost)


def still_needed(at, races):
    if not 3 <= at.hour < 23:
        return False
    if not races:
        return True
    if any(r.get("status") == "scheduled" and not r.get("deadline_jst") for r in races.values()):
        return True
    return any(d + timedelta(minutes=15) > at for d in deadlines(races, at))


def queue_successor(env, run=subprocess.run):
    """Use the existing single-writer concurrency group. Fail closed on API errors."""
    repo = env.get("GITHUB_REPOSITORY")
    if (repo != "kengoaota/boatrace-analysis" or env.get("GITHUB_REF") != "refs/heads/main"
            or not env.get("GITHUB_RUN_ID") or not env.get("GH_TOKEN")):
        return False
    try:
        proc = run(["gh", "run", "list", "--repo", repo, "--workflow", "collect-live.yml",
                    "--limit", "30", "--json", "databaseId,status,event,headBranch"],
                   check=True, capture_output=True, text=True, timeout=12)
        rows = json.loads(proc.stdout)
        if not isinstance(rows, list) or not any(str(r['databaseId']) == env['GITHUB_RUN_ID'] for r in rows):
            return False
        others = [r for r in rows if str(r["databaseId"]) != env["GITHUB_RUN_ID"]
                  and r["status"] != "completed" and r["headBranch"] == "main"
                  and r["event"] != "push"]
        if others:
            print("Existing successor or manual request retained", flush=True)
            return True
        run(["gh", "workflow", "run", "collect-live.yml", "--repo", repo, "--ref", "main",
             "-f", "mode=monitor"], check=True, capture_output=True, timeout=12)
        print("Queued next single-writer monitor", flush=True)
        return True
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print("::warning::Handoff check unavailable: " + type(exc).__name__, flush=True)
        return False


def stale(path, launched, seconds):
    try:
        last = max(launched, path.stat().st_mtime)
    except OSError:
        last = launched
    return seconds - last >= STALE_SECONDS


def stop_child(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=5)
    except ProcessLookupError:
        child.wait(timeout=5)


def supervise(destination, venue=None):
    start = now()
    if not 3 <= start.hour < 23:
        return 0
    root = destination / str(start.date())
    def races():
        return read(root / "schedule.json").get("races") or {}
    end = session_end(start, races())
    print(f"Live collection {start.isoformat()} through {end.isoformat()}", flush=True)
    child = None
    restarts = checks = 0
    # No detached child may survive a workflow cleanup.
    def shutdown(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        while now() < end:
            left = (end-now()).total_seconds()
            if left <= 0:
                break
            args = [sys.executable, str(ROOT / "fast_live.py"), str(destination),
                    "--minutes", str(max(1, math.ceil(left/60))), "--until", end.isoformat()]
            if venue is not None:
                args += ["--venue", str(venue)]
            launched = time.time()
            child = subprocess.Popen(args, start_new_session=True)
            stalled = False
            while child.poll() is None:
                at = now()
                left = (end-at).total_seconds()
                if left < -105:
                    print("::error::Collector shutdown exceeded drain budget", flush=True)
                    stop_child(child)
                    return 1
                if left > 0 and stale(root/"collector_status.json", launched, time.time()):
                    print("::warning::Collector heartbeat expired, stopping old worker first", flush=True)
                    stalled = True
                    stop_child(child)
                    break
                if (venue is None and checks < len(HANDOFF_SECONDS)
                        and 0 < left <= HANDOFF_SECONDS[checks]):
                    checks += 1
                    if (still_needed(end, races())
                            and not read(root/"collector_status.json").get("transport", {}).get("paused")):
                        if queue_successor(os.environ):
                            checks = len(HANDOFF_SECONDS)
                time.sleep(3)
            rc = child.wait()
            if now() >= end or not still_needed(now(), races()):
                return rc
            if not stalled and rc == 0 and not races():
                return 0
            if restarts >= 2:
                print("::error::Collector restart limit reached", flush=True)
                return rc or 1
            # Read saved observations again. The same persisted source cooldown
            # remains binding, including after an unexpected process exit.
            wait = (15, 45)[restarts]
            restarts += 1
            print(f"::warning::Collector exited early rc={rc}, restart {restarts} in {wait}s", flush=True)
            time.sleep(wait)
        return 0
    finally:
        if child is not None:
            stop_child(child)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument("--venue", type=int, choices=range(1, 25))
    args = parser.parse_args()
    if args.mode == "plan":
        print(select_mode(now(), os.getenv("EVENT"), os.getenv("SCHEDULE"), os.getenv("MODE")))
    else:
        if args.destination is None:
            parser.error("run needs a destination")
        raise SystemExit(supervise(args.destination, args.venue))
