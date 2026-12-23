"""Backfill official closing exacta odds for dates missing from live capture.

The output is deliberately separate from pre-cutoff research data. Closing odds
must not be used as a substitute for 15-minute or 10-minute odds.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import requests
from bs4 import BeautifulSoup

EXPECTED = {f"{a}-{b}" for a in range(1, 7) for b in range(1, 7) if a != b}
JST = "+09:00"


def parse_ordered(html: str) -> dict[str, float]:
    soup = BeautifulSoup(html, "html.parser")
    label = soup.find("span", class_="title7_mainLabel",
                     string=lambda x: x and x.strip() == "2連単オッズ")
    if label is None:
        raise ValueError("missing exacta heading")
    table = label.find_next("table")
    if table is None:
        raise ValueError("missing exacta table")
    rows = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if cells:
            rows.append(cells)
    result = {}
    for row in rows:
        if len(row) < 12:
            continue
        for a in range(1, 7):
            other, value = row[(a - 1) * 2:(a * 2)]
            if other not in {"1", "2", "3", "4", "5", "6"} or int(other) == a:
                continue
            raw = value.replace(",", "").strip()
            if raw in {"", "-", "--", "—", "欠場", "返還"}:
                continue
            try:
                quote = float(raw)
            except ValueError:
                continue
            if quote > 0:
                result[f"{a}-{other}"] = quote
    if set(result) != EXPECTED:
        raise ValueError(f"incomplete exacta matrix: {len(result)}/30")
    return result


def load_schedule(root: Path, day: str) -> dict:
    path = root / "live" / day / "schedule.json"
    data = json.loads(path.read_text())
    return data.get("races", {})


def fetch(session: requests.Session, day: str, key: str, delay: float) -> dict:
    venue, race = key.split("-")
    query = urlencode({"hd": day.replace("-", ""), "jcd": venue, "rno": int(race)})
    url = f"https://www.boatrace.jp/owpc/pc/race/odds2tf?{query}"
    last = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            odds = parse_ordered(response.text)
            return {
                "schema": "official-closing-exacta-v1",
                "policy": "official-closing-only",
                "date": day,
                "key": key,
                "cutoff": None,
                "fetched_at": datetime.now().astimezone().isoformat(),
                "source_url": url,
                "odds": odds,
                "quote_count": len(odds),
            }
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{day} {key}: {last}") from last


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--delay", type=float, default=0.8)
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "boatrace-research-official-backfill/1.0"
    start = datetime.fromisoformat(args.start).date()
    end = datetime.fromisoformat(args.end).date()
    day = start
    saved = failed = 0
    while day <= end:
        day_text = day.isoformat()
        try:
            races = load_schedule(args.repo_root, day_text)
        except FileNotFoundError:
            day = day.fromordinal(day.toordinal() + 1)
            continue
        for key, row in sorted(races.items()):
            target = args.repo_root / "live" / day_text / "exacta_closing_official" / f"{key}.json"
            if target.exists():
                continue
            try:
                payload = fetch(session, day_text, key, args.delay)
                payload["cutoff"] = f"{day_text}T{row.get('deadline_jst', '')}:00{JST}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                saved += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"FAILED {day_text} {key}: {exc}")
            time.sleep(args.delay)
        day = day.fromordinal(day.toordinal() + 1)
    print(json.dumps({"saved": saved, "failed": failed,
                      "policy": "official-closing-only"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
