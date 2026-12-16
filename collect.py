"""Collect daily BOAT RACE B/K archives and publish checked date directories."""
import argparse
from datetime import date, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from time import sleep
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

SOURCE = "https://www1.mbrace.or.jp/od2"
FIRST_DAILY_DATE = date(2026, 12, 1)
# quant-fixed-history-recovered/official_b/b261208.json is marked
# unavailable_manual_review. The existing explicit single-date flow remains.
MANUAL_REVIEW = {date(2026, 12, 8)}
DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
DATE_PATTERNS = {"B": r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日",
                 "K": r"(\d{4})/\s*(\d{1,2})/\s*(\d{1,2})"}


def inspect(path: Path, kind: str, day: date) -> set[int]:
    result = subprocess.run(
        ["bsdtar", "-xOf", str(path)], check=True, capture_output=True, timeout=20
    )
    lines = result.stdout.decode("cp932").translate(DIGITS).splitlines()
    if not lines or lines[0] != f"START{kind}" or lines[-1] != f"FINAL{kind}":
        raise ValueError("missing start or end of archive")
    markers = re.compile(rf"(\d{{2}}){kind}(BGN|END)")
    venues = set()
    active = None
    header_day = None
    for line in lines[1:-1]:
        if marker := markers.fullmatch(line):
            venue, event = int(marker[1]), marker[2]
            if event == "BGN" and active is None and venue not in venues and 1 <= venue <= 24:
                active, header_day = venue, None
            elif event == "END" and active == venue and header_day == day:
                venues.add(venue)
                active = None
            else:
                raise ValueError(f"unexpected venue marker: {line}")
        elif active is not None and header_day is None:
            if match := re.search(DATE_PATTERNS[kind], line):
                header_day = date(*map(int, match.groups()))
    if active is not None or not venues:
        raise ValueError("missing or incomplete venue blocks")
    return venues


class ArchiveRestricted(ValueError):
    """Do not attempt another date after a source denial."""


def collect(root: Path, day: date) -> str:
    destination = root / day.isoformat()
    with TemporaryDirectory(prefix="boatrace-", dir=root.parent) as directory:
        staging = Path(directory) / day.isoformat()
        staging.mkdir()
        files = {}
        for kind in "BK":
            filename = f"{kind}{day:%y%m%d}.lzh"
            url = f"{SOURCE}/{kind}/{day:%Y%m}/{filename.lower()}"
            path = staging / filename
            if destination.exists():
                path = destination / filename
            else:
                # One bounded retry only for transient errors. A denial or
                # a missing archive must not trigger curl's automatic retries.
                for attempt in range(2):
                    response = subprocess.run(
                        ["curl", "--fail-with-body", "--silent", "--show-error", "--location",
                         "--max-time", "25",
                         "--output", str(path), "--write-out", "%{http_code}", url],
                        capture_output=True, text=True, timeout=100,
                    )
                    if (attempt or response.returncode == 0 or
                            response.stdout not in {"502", "503", "504", "000"}):
                        break
                    sleep(10)
                if response.returncode:
                    if response.stdout in {"401", "403", "429"}:
                        raise ArchiveRestricted(f"Archive source HTTP {response.stdout}")
                    raise ValueError(f"{kind} archive HTTP {response.stdout or 'unknown'}, curl exit {response.returncode}")
            files[kind] = {
                "filename": filename, "source": url,
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "venues": sorted(inspect(path, kind, day)),
            }

        missing = sorted(set(files["B"]["venues"]) - set(files["K"]["venues"]))
        extra = set(files["K"]["venues"]) - set(files["B"]["venues"])
        if extra:
            raise ValueError(f"result venues missing from program: {sorted(extra)}")
        manifest = {"date": day.isoformat(), "files": files, "venues_without_results": missing}
        if destination.exists():
            if json.loads((destination / "manifest.json").read_text()) != manifest:
                raise ValueError("stored archives differ from the manifest")
            outcome = "already verified"
        else:
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            staging.rename(destination)
            outcome = "saved"
        if missing:
            outcome += f" (program venues without official results: {missing})"
        return outcome


def repair_candidates(root, latest, now, attempts):
    """Only absent older days. Never replace or 'repair' a verified directory."""
    if now.hour >= 7 and now.hour != 23:
        return []
    gaps = []
    day = FIRST_DAILY_DATE
    while day < latest - timedelta(days=2) and len(gaps) < 3:
        if day not in MANUAL_REVIEW and not (root / day.isoformat()).exists() and attempts.get(str(day), 0) < 2:
            gaps.append(day)
        day += timedelta(days=1)
    return gaps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--date", type=date.fromisoformat, help="One archive date in JST")
    parser.add_argument("--repair-gaps", action="store_true", help="Bounded off-peak catch-up for scheduled runs")
    args = parser.parse_args()
    jst = ZoneInfo("Asia/Tokyo")
    now = datetime.now(jst)
    latest = now.date() - timedelta(days=1)
    if args.date and args.date > latest:
        parser.error("choose yesterday or an earlier date in Japan")
    days = [args.date] if args.date else [
        day for offset in (2, 1, 0)
        if (day := latest - timedelta(days=offset)) >= FIRST_DAILY_DATE
    ]
    args.destination.mkdir(parents=True, exist_ok=True)
    marker = args.destination.parent / "archive-recovery.json"
    state = json.loads(marker.read_text()) if marker.exists() else {}
    if state.get("pause_until", "") > now.isoformat():
        print("::warning::Archive source cooldown active until " + state["pause_until"])
        return 1
    attempts = state.setdefault("attempts", {})
    repairs = repair_candidates(args.destination, latest, now, attempts) if args.repair_gaps and not args.date else []
    if args.repair_gaps and not args.date:
        for waiting in sorted(MANUAL_REVIEW):
            if waiting <= latest and not (args.destination / str(waiting)).exists():
                print(f"::warning::Program {waiting} is pending review. No automatic download.")
    failed = False
    for day in days + repairs:
        if day in repairs:
            if 7 <= datetime.now(jst).hour < 23:
                break
            attempts[str(day)] = attempts.get(str(day), 0) + 1
        try:
            print(f"{day}: {collect(args.destination, day)}", flush=True)
            attempts.pop(str(day), None)
        except ArchiveRestricted as error:
            state["pause_until"] = (datetime.now(jst) + timedelta(hours=1)).isoformat()
            print(f"::warning::{error}. Stopping remaining requests.")
            failed = True
            break
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            failed = True
            print(f"{day}: failed: {error}", flush=True)
    if attempts or state.get("pause_until") or marker.exists():
        marker.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
