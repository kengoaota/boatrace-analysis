"""Read-only snapshot adapter. Keep forecasts, data availability and outcomes separate."""
from datetime import date, datetime, timedelta
from pathlib import Path
import gzip
import hashlib
import json
import re
import subprocess
import unicodedata

from independent_five_exacta_20261226 import valid, ts, ex_features, read, settled
from x20_rank_features import ordered, TRIPLES
from x20_replay_cash import refund_lanes

LIVE = Path("live-snapshot")
IND = Path("ind-snapshot")
CACHE = Path("scene-cache")
FIRST = "2026-12-09"
LAST = "2026-12-30"
SOURCE = (
    ("2026-12-01", "2026-12-26", "ec95435581d0948ae434e4878534365cdf02ceef",
     "6c86b5f19c4182653ba8b3d8bf7960c5dffbbd53"),
    ("2026-12-27", "2026-12-27", "862f7c15c4e4d163a0e1df119d07f9c603f059cd",
     "c2d25d7d57380363f0451f31dccb8f0380be7fa8"),
    (LAST, LAST, "a41f2ca542ba25f7401e26b26bfb1e080e5c1f74",
     "8080de463f65673bbafe22c47d45e170f3435f00"),
)


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()


def pins():
    groups = list(SOURCE)
    for d, p in read(Path("research/x20_forward_request.json")).items():
        assert date.fromisoformat(d).isoformat() == d
        if d in ("2026-12-28", "2026-12-29") or d > LAST:
            groups.append((d, d, p["live"], p["ind"]))
    dates = {}
    for first, last, live, ind in sorted(groups):
        for ref in (live, ind):
            assert re.fullmatch("[a-f0-9]{40}", ref)
        for i in range((date.fromisoformat(last) - date.fromisoformat(first)).days + 1):
            d = (date.fromisoformat(first) + timedelta(days=i)).isoformat()
            assert d not in dates
            dates[d] = (live, ind)
    assert len([d for d in dates if d <= LAST]) == 30
    return dates


def snapshot(repo, ref, days):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True)
    since = date.fromisoformat(days[0]) - timedelta(days=2)
    git("sparse-checkout", "set", "--no-cone", "/README.md")
    git("fetch", "--no-tags", "--filter=blob:none", "--shallow-since="+since.isoformat()+"T00:00:00Z", "origin", ref)
    git("checkout", "--detach", ref)
    assert git("rev-parse", "HEAD").strip() == ref
    paths = []
    for d in days:
        if repo == LIVE:
            paths.extend(f"live/{d}/{f}" for f in ("schedule.json", "results/"))
            if d >= FIRST:
                paths.extend(f"live/{d}/{f}/" for f in ("morning_entries", "recovery_entries", "exhibition_live"))
                paths.append(f"live/{d}/timed/*/*-15.json")
        elif d >= FIRST:
            paths.append(f"{d}/x20_predictions/*/*/X20_60d_venue_frozen.json")
    if not paths:
        return {}
    git("sparse-checkout", "set", "--no-cone", *["/"+s for s in paths])
    times = {}
    for line in git("log", "--first-parent", "--format=@%ct", "--name-only", "--no-renames", "--", *paths).splitlines():
        if line.startswith("@"):
            stamp = int(line[1:])
        elif line:
            times.setdefault(line, stamp)
    assert times, (str(repo), days)
    return times


def norm(s):
    return unicodedata.normalize("NFKC", str(s)).strip()


def entries(page):
    ans = {}
    for row in (page.get("tables") or [[]])[0]:
        try:
            lane = norm(row[0])
            if lane not in list("123456"):
                continue
            m = re.match(r"(\d{4})\s*/\s*([AB][12])", norm(row[2]))
            f, _, st = norm(row[3]).split()
            win = float(row[4].split()[0])
            local = float(row[5].split()[0])
            motor = float(row[6].split()[1])
            st = float(st)
            if not (m and 0 < win <= 10 and 0 <= local <= 10 and 0 <= motor <= 100 and 0 < st < 1):
                continue
            ans[lane] = [m[1], m[2], int(f.removeprefix("F")), st, win, local or None, motor or None]
        except (IndexError, ValueError, TypeError, AttributeError):
            continue
    if len(ans) == len({v[0] for v in ans.values()}) == 6:
        return ans


def weather_at(page, d, key, schedule):
    info = page.get("preview") or {}
    label = norm(info.get("weather_source_label"))
    at = ts(page["fetched_at"])
    stamp = re.search(r"(\d{1,2}):(\d{2})", label)
    prior = re.search(r"(\d{1,2})\s*R時点", label)
    if stamp:
        when = at.replace(hour=int(stamp[1]), minute=int(stamp[2]), second=0, microsecond=0)
        kind = "clock"
    elif prior and 0 < int(prior[1]) < int(key[-2:]):
        source = schedule.get(key[:3]+"%02d" % int(prior[1]), {})
        observed = ts(source.get("deadline_observed_at"))
        if not observed or observed > at or not source.get("deadline_jst"):
            return
        when = datetime.fromisoformat(d+"T"+source["deadline_jst"]+":00+09:00")
        kind = "prior_race"
    else:
        return
    # For a race label, time since that race's cutoff is a proxy for age.
    wind, wave = float(info["weather"]["wind_m_s"]), float(info["weather"]["wave_cm"])
    age = (at-when).total_seconds()
    if 0 <= age <= 3600 and 0 <= wind < 60 and 0 <= wave < 200:
        return [wind, wave], [kind, label, int(age)]


def exhibition(page, d, key, schedule):
    info = page.get("preview") or {}
    data = ex_features(page)
    if not data or len(set(c for t, c in data.values())) != 6:
        return
    tilt = {str(b.get("boat")): norm(b.get("tilt_raw")).replace("−", "-") for b in info["boats"]}
    rows = {str(i): [round(t*100), c, tilt.get(str(i))] for i, (t, c) in data.items()}
    # A missing weather timestamp is never treated as calm.
    try:
        pair = weather_at(page, d, key, schedule)
        if pair:
            return rows, *pair
    except (ValueError, KeyError, TypeError):
        pass
    return rows, None, None


def forecast(doc, key, cut, commit):
    at = ts(doc.get("calculated_at"))
    if not (at and doc.get("status") == "saved" and doc.get("key") == key
            and not doc.get("retrospective") and ts(doc.get("cutoff")) == cut
            and cut.replace(hour=0, minute=0) <= at < cut and commit >= at.timestamp()-1):
        return
    if any(str(doc.get(k) or "") >= cut.date().isoformat() for k in ("history_base", "history_through")):
        return
    for k in ("entry_fetched_at", "exhibition_fetched_at", "g_calculated_at"):
        if doc.get(k) and (not ts(doc[k]) or ts(doc[k]) > at):
            return
    prob = doc.get("probabilities") or []
    if len(prob) != 120 or not all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in prob) or abs(sum(prob)-1) >= .01:
        return
    for minute in (8, 5):
        if max(at.timestamp(), commit) <= cut.timestamp()-minute*60:
            return minute, prob


def observe(d, k, cut, lt, it, schedule):
    rev = cut.strftime("%H%M")
    xp = f"{d}/x20_predictions/{k}/{rev}/X20_60d_venue_frozen.json"
    result = forecast(read(IND/xp), k, cut, it.get(xp, 0))
    if not result:
        return {"missing": "x20_by_T5"}
    minute, prob = result
    at = cut - timedelta(minutes=minute)
    root = LIVE/"live"/d

    def available(path):
        stored = lt.get(str(path.relative_to(LIVE)), 0)
        return read(path) if 0 < stored <= at.timestamp() else {}

    def latest(items, parser):
        for x in sorted((x for x in items if valid(x, cut, at)), key=lambda a:a["fetched_at"], reverse=True):
            v = parser(x)
            if v:
                return v

    pages = available(root/"timed"/k/(rev+"-15.json")).get("pages", {})
    card = latest([available(root/f/(k+".json")) for f in ("morning_entries", "recovery_entries")]
                  + [pages.get("racelist", {})], entries)
    ex = latest([available(p).get("pages", {}).get("beforeinfo", {}) for p in sorted((root/"exhibition_live"/k).glob("*.json"))]
                + [pages.get("beforeinfo", {})], lambda p:exhibition(p, d, k, schedule))
    page = pages.get("odds3t", {})
    book = {}
    if valid(page, cut, at):
        try:
            f, pub = ts(page["fetched_at"]), ts(page["publisher_at"])
            prices = {s.replace("-", ""):float(v) for s, v in page["odds"].items()}
            if (840 <= (cut-f).total_seconds() <= 960 and 840 <= (cut-pub).total_seconds() <= 1020
                    and pub <= f and ordered(prices, TRIPLES)):
                book = prices
        except (KeyError, ValueError, TypeError, AttributeError):
            pass
    return dict(m=minute, prob=prob, entry=card, ex=ex[0] if ex else None,
                weather=ex[1] if ex else None, provenance=ex[2] if ex else None,
                book=book, at=at.timestamp(), x_commit=it[xp])


def starts(tables):
    ids, times, style = {}, {}, ""
    for tab in tables:
        if not tab or not tab[0]:
            continue
        title = norm(tab[0][0])
        if title == "着":
            for row in tab[1:]:
                if len(row) >= 3 and re.match(r"^\d{4}\b", norm(row[2])):
                    ids[norm(row[1])] = norm(row[2])[:4]
        if title == "スタート情報":
            for c, row in enumerate(tab[1:], 1):
                m = re.match(r"^([1-6])\s+(0?\.\d{2})\b", norm(row[0])) if row else None
                if m:
                    times[m[1]] = (c, float(m[2]))
        if title == "決まり手" and len(tab) > 1 and tab[1]:
            style = norm(tab[1][0]).replace("捲", "まく")
    if set(ids) == set(times) == set("123456") and len(set(ids.values())) == 6:
        return {s:[ids[s], c, 1+sum(t2 < t for _, t2 in times.values())]
                for s, (c, t) in times.items()}, style
    return {}, style


def outcome(d, k, cut, lt):
    rel = f"live/{d}/results/{k}.json"
    doc = read(LIVE/rel)
    when = ts(doc.get("fetched_at"))
    if doc.get("status") != "confirmed" or not when or when <= cut:
        return {"missing": doc.get("status") if doc.get("status") != "confirmed" and doc else "no_verified_result"}
    wins = {}
    for tab in doc["tables"]:
        for r in tab:
            if len(r) >= 3 and norm(r[0]) == "3連単":
                p = re.sub("[^1-6]", "", norm(r[1]))
                yen = re.sub("[^0-9]", "", norm(r[2]))
                if p in TRIPLES and yen:
                    wins[p] = int(yen)
    exact = settled(LIVE/rel)
    if len(wins) != 1 or not exact or len(exact) != 1:
        return {"missing":"no_unique_payout"}
    w, pay = next(iter(wins.items()))
    pair, pay2 = next(iter(exact.items()))
    returned = refund_lanes(doc)
    if "".join(map(str, pair)) != w[:2] or set(returned).intersection(w) or min(pay, pay2) <= 0:
        return {"missing":"mismatch"}
    races, style = starts(doc["tables"])
    stored = lt.get(rel)
    return dict(w=w, pay=pay, pay2=pay2, refund=returned, racers=races, style=style,
                known=max(stored, when.timestamp()) if stored else None)


def stage():
    CACHE.mkdir(exist_ok=True)
    groups = {}
    targets = {}
    for d, refs in pins().items():
        path = CACHE/(d+"-"+digest([refs,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()])+".gz")
        targets[d] = path
        if not path.exists():
            groups.setdefault(refs, []).append(d)
    for (live, ind), days in groups.items():
        lt = snapshot(LIVE, live, days)
        it = snapshot(IND, ind, days)
        for d in days:
            sched = read(LIVE/"live"/d/"schedule.json").get("races")
            assert sched, d
            data = {}
            for k, r in sorted(sched.items()):
                assert k == "%02d-%02d" % (int(r["venue"]), int(r["race"]))
                if not r.get("deadline_jst"):
                    data[k] = [{"missing":"deadline"}, {"missing":"deadline"}]
                    continue
                cut = datetime.fromisoformat(d+"T"+r["deadline_jst"]+":00+09:00")
                inputs = observe(d, k, cut, lt, it, sched) if d >= FIRST else {}
                data[k] = [inputs, outcome(d, k, cut, lt)]
            targets[d].write_bytes(gzip.compress(encode(data), compresslevel=4, mtime=0))
            print("STAGED", d, len(data), sum("prob" in a for a,b in data.values()),
                  sum("w" in b for a,b in data.values()), flush=True)
    return {d:json.loads(gzip.decompress(p.read_bytes())) for d,p in targets.items()}
