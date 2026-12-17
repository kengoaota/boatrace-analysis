"""Store timestamped BOAT RACE race-day observations and confirmed results."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time, timedelta
import argparse
import json
import os
from pathlib import Path
import re
import threading
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

JST = ZoneInfo("Asia/Tokyo")
SOURCE = "https://www.boatrace.jp/owpc/pc/race"
CLOCK = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")
RACE_PATH = {"racelist", "raceresult"}
_HTTP = threading.local()
_FAST_PAGES = {'pay','racelist','beforeinfo','odds3f','odds3t','odds2tf','raceresult'}

def response_body(url):
    """One reusable HTTPS session per worker, bounded response size, no hidden retry."""
    try:
        import requests
        import urllib3
    except ImportError:
        with urlopen(url, timeout=16) as response:
            return response.read(2_000_001)
    if not hasattr(_HTTP,'session'):
        _HTTP.session=requests.Session()
    try:
        with _HTTP.session.get(url,timeout=(5,16),stream=True) as response:
            response.raise_for_status()
            return response.raw.read(2_000_001,decode_content=True)
    except (requests.RequestException,urllib3.exceptions.HTTPError) as exc:
        raise OSError(str(exc)) from exc



def stamp(value):
    return value.isoformat(timespec="seconds")


def request(page, day, venue=None, race=None):
    query = {"hd": day.strftime("%Y%m%d")}
    if venue is not None:
        query.update(jcd=f"{venue:02}", rno=race)
    url = f"{SOURCE}/{page}?{urlencode(query)}"
    parser="lxml" if page in _FAST_PAGES else "html.parser"
    def parse(raw):
        from bs4 import FeatureNotFound
        try:return BeautifulSoup(raw,parser)
        except FeatureNotFound:return BeautifulSoup(raw,"html.parser")
    parsed=None
    if os.environ.get('BOATRACE_TRANSPORT') == 'http_first':
        from stable_transport import fetch
        def needs_render(raw):
            nonlocal parsed
            doc=parse(raw)
            parsed=(raw,doc)
            frame=doc.select_one('.contentsFrame1')
            title=doc.title.get_text(' ',strip=True) if doc.title else ''
            # Render only a known official HTML shell. No retries for
            # unexpected pages, explicit refusals or incomplete live markets.
            if not frame or 'BOAT RACE' not in title:return False
            if page=='pay':return not bool(frame.select_one('td[data-href]'))
            if page in ('odds3f','odds3t','odds2tf','racelist','beforeinfo','raceresult'):
                return not bool(frame.select_one('table tr td'))
            return False
        body=fetch(url,needs_render)
    elif os.environ.get('BOATRACE_TRANSPORT') == 'browser':
        from public_browser import response_body as browser_body
        body = browser_body(url)
    else:
        body = response_body(url)
    fetched_at = datetime.now(JST)
    if len(body) > 2_000_000:
        raise ValueError("response exceeded size limit")
    soup=parsed[1] if parsed is not None and parsed[0] is body else parse(body)
    if not soup.select_one(".contentsFrame1"):
        raise ValueError(f"missing race content on {page}")
    return soup, fetched_at, url


def race_index(soup, day):
    races = {}
    for cell in soup.select("td[data-href]"):
        target = urlsplit(cell["data-href"])
        page = target.path.split("/")[-1]
        query = parse_qs(target.query)
        if page not in RACE_PATH or query.get("hd") != [day.strftime("%Y%m%d")]:
            continue
        venue, race = int(query["jcd"][0]), int(query["rno"][0])
        if not (1 <= venue <= 24 and 1 <= race <= 12):
            raise ValueError("invalid venue or race number")
        key = venue, race
        value = races.setdefault(key, {"venue": venue, "race": race})
        text = cell.get_text(" ", strip=True)
        if page == "racelist" and CLOCK.fullmatch(text):
            value["deadline_jst"] = text
        elif page == "raceresult":
            value["result_posted"] = True
    if not races:
        raise ValueError("no matching races in official payout index")
    return races


def tables(soup):
    return [
        [[cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"], recursive=False)]
         for row in table.find_all("tr")]
        for table in soup.select(".contentsFrame1 table")
    ]


def unordered_odds(soup):
    heading = soup.find("span", class_="title7_mainLabel", string="2連複オッズ")
    if heading is None:
        return {}
    table = heading.find_next("table")
    if table is None:
        raise ValueError("missing 2-place odds table")
    odds = {}
    for row in table.select("tbody tr"):
        cells = row.find_all("td", recursive=False)
        if len(cells) != 12:
            raise ValueError("unexpected 2-place odds table width")
        for lane, offset in enumerate(range(0, 12, 2), start=1):
            opponent, value = cells[offset:offset + 2]
            other = opponent.get_text(strip=True)
            if not re.fullmatch("[1-6]", other) or int(other) <= lane:
                continue
            raw = value.get_text(strip=True)
            odds[f"{lane}-{other}"] = float(raw) if re.fullmatch(r"\d+\.\d+", raw) and float(raw) > 0 else None
    if len(odds) != 15:
        raise ValueError("expected 15 two-boat combinations")
    return odds


def upcoming(day, info):
    venue, race = info["venue"], info["race"]
    deadline = datetime.combine(day, time.fromisoformat(info["deadline_jst"]), JST)
    data = {}
    errors = []
    for field, page in (("odds_2f", "odds2tf"), ("exhibition", "beforeinfo"), ("entry", "racelist")):
        try:
            soup, fetched_at, url = request(page, day, venue, race)
            if fetched_at >= deadline:
                break
            if field == "odds_2f":
                odds = unordered_odds(soup)
                refresh = soup.select_one(".tab4_refreshText")
                updated = CLOCK.search(refresh.get_text(" ", strip=True)) if refresh else None
                if odds and updated and updated[0] < info["deadline_jst"] and updated[0] <= fetched_at.strftime("%H:%M"):
                    data[field] = {"pairs": odds, "published_time_jst": updated[0],
                                   "fetched_at": stamp(fetched_at), "source": url}
            else:
                rows = tables(soup)
                if len(rows) >= 2:
                    data[field] = {"tables": rows[1:], "fetched_at": stamp(fetched_at), "source": url}
        except (OSError, ValueError) as error:
            errors.append(f"{venue:02}/{race:02} {page}: {error}")
    return data, errors


def result(day, venue, race):
    soup, fetched_at, url = request("raceresult", day, venue, race)
    rows = tables(soup)
    scores = next((table for table in rows if table and table[0][:2] == ["着", "枠"]), [])
    payouts = next((table for table in rows if table and table[0][:3] == ["勝式", "組番", "払戻金"]), [])
    cancelled = re.search(r"(レース中止|レース不成立|競走不成立)", soup.select_one(".contentsFrame1").get_text(" ", strip=True))
    if not (scores and payouts) and not cancelled:
        raise ValueError("official detail does not yet show a confirmed result")
    return {"venue": venue, "race": race, "source": url, "fetched_at": stamp(fetched_at),
            "status": "cancelled" if cancelled else "confirmed", "tables": rows[1:],
            "payout_2f": [row for row in payouts if row and row[0] == "2連複"]}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def collect(destination, venue_filter):
    started = datetime.now(JST)
    day = started.date()
    root = destination / day.isoformat()
    soup, fetched_at, url = request("pay", day)
    index = race_index(soup, day)
    observations, pending_results, errors = {}, {}, []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for (venue, race), info in sorted(index.items()):
            if venue_filter is not None and venue != venue_filter:
                continue
            if cutoff := info.get("deadline_jst"):
                deadline = datetime.combine(day, time.fromisoformat(cutoff), JST)
                if timedelta() < deadline - fetched_at <= timedelta(minutes=35):
                    observations[workers.submit(upcoming, day, info)] = info
            if info.get("result_posted"):
                path = root / "results" / f"{venue:02}-{race:02}.json"
                if not path.is_file():
                    pending_results[path] = venue, race
        for future in as_completed(observations):
            data, issues = future.result()
            observations[future].update(data)
            errors.extend(issues)
        snapshot_path = root / "snapshots" / f"{started:%H%M%S}-{started.microsecond:06}.json"
        write_json(snapshot_path, {"date": day.isoformat(), "started_at": stamp(started),
                                   "index_fetched_at": stamp(fetched_at), "index_source": url,
                                   "races": list(index.values()), "issues": sorted(errors)})
        results = {workers.submit(result, day, *race): path for path, race in pending_results.items()}
        saved = 0
        for future in as_completed(results):
            path = results[future]
            try:
                write_json(path, future.result())
                saved += 1
            except (OSError, ValueError) as error:
                errors.append(f"{path.stem} result: {error}")
    print(f"{stamp(started)}: {len(index)} races, "
          f"{sum(race.get('result_posted', False) for race in index.values())} posted results, "
          f"{saved} newly saved results, "
          f"{sum('odds_2f' in race for race in index.values())} pre-deadline odds snapshots")
    for error in sorted(errors):
        print(f"Fetch issue: {error}")
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--venue", type=int, choices=range(1, 25))
    options = parser.parse_args()
    raise SystemExit(collect(options.destination, options.venue))
