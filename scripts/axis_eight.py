"""Prior-day counts and saved 2 percentage point / zero-exclusion forecasts."""
import json
import math
from datetime import datetime
from urllib.parse import urlsplit, parse_qs
import re
from collections import Counter, defaultdict
from itertools import permutations


def history_counts(live, day):
    national = Counter()
    venues = defaultdict(Counter)
    for folder in sorted(live.glob("20??-??-??")):
        if not "2026-12-01" <= folder.name < str(day):
            continue
        for path in (folder / "results").glob("*.json"):
            result = json.loads(path.read_bytes())
            tables = result.get("tables") or []
            if result.get("status") != "confirmed":
                continue
            if any(any(row) for table in tables if table and table[0] == ["返還"] for row in table[1:]):
                continue
            orders = [row[1] for table in tables for row in table if len(row) >= 3 and row[0] == "3連単"]
            if len(orders) != 1:
                continue
            order = tuple(map(int, re.findall("[1-6]", orders[0])))
            if len(order) == len(set(order)) == 3:
                national[order] += 1
                venues[path.stem.split("-")[0]][order] += 1
    return national, venues


def select(summary, venue, counts):
    national, venues = counts
    if not national:
        return None
    local = venues[venue]
    pairs = summary["fixed_pairs"]
    eligible = [p for p in pairs if p["probability"] >= pairs[0]["probability"] - 0.02]

    def frequency(pair):
        return sum(n for order, n in local.items() if set(pair["lanes"]).issubset(order))

    chosen = max(eligible, key=frequency)
    axis = set(chosen["lanes"])
    orders = [order for order in permutations(summary["remaining"], 3) if axis.issubset(order)]
    orders.sort(key=lambda order: (-national[order] - 2 * local[order], order))
    if len(orders) != 12:
        raise ValueError("expected two non-excluded opponents")
    full = [order for order in permutations(range(1, 7), 3) if axis.issubset(order)]
    encode = lambda order: "".join(map(str, order))
    return {"policy": "venue-2pp-zero-excluded-v1", "lanes": chosen["lanes"],
            "probability": chosen["probability"],
            "tickets24": [encode(order) for order in full],
            "tickets12": [encode(order) for order in orders],
            "tickets": [encode(order) for order in orders[:8]]}

def high_odds_axis(summary, key, counts, snapshots, cutoff, now):
    """Freeze one coherent pre-cutoff market, keeping legacy order for ties."""
    if not now < cutoff:
        return None
    axis = select(summary, key.split("-")[0], counts)
    if not axis:
        return None
    venue, race = key.split("-")
    valid = []
    for record in snapshots:
        try:
            page = record["pages"]["odds3t"]
            if page["status"] != "saved" or page["matrix_complete"] is not True:
                continue
            if any(datetime.fromisoformat(r["deadline"]) != cutoff for r in (record, page)):
                continue
            source = urlsplit(page["source"])
            query = parse_qs(source.query)
            if (source.path.split("/")[-1] != "odds3t" or query["hd"] != [cutoff.strftime("%Y%m%d")]
                    or query["jcd"] != [venue] or query["rno"] != [str(int(race))]):
                continue
            fetched = datetime.fromisoformat(page["fetched_at"])
            published = datetime.fromisoformat(page["publisher_at"])
            if not (published <= fetched <= now and
                    published.astimezone(cutoff.tzinfo).date() == cutoff.date()):
                continue
            quotes = {t: float(page["odds"]["-".join(t)]) for t in axis["tickets12"]}
            if not all(math.isfinite(v) and v > 0 for v in quotes.values()):
                continue
            valid.append((fetched, published, quotes, record["slot"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    if not valid:
        return None
    fetched, published, quotes, slot = max(valid, key=lambda item: item[:2])
    ranked = sorted(axis["tickets12"], key=quotes.get, reverse=True)
    axis.update(policy="venue-2pp-zero-excluded-high-odds-v2", odds_used=True,
                odds_at=fetched.isoformat(), publisher_at=published.isoformat(),
                odds_slot=slot, ticket_odds=quotes, tickets12=ranked, tickets=ranked[:8])
    return axis


def selftest():
    # Check the existing selection rule; no outcome from the forecast day.
    summary = {"remaining": [1, 2, 3, 4], "fixed_pairs": [
        {"lanes": [1, 2], "probability": .60},
        {"lanes": [1, 3], "probability": .59},
        {"lanes": [1, 4], "probability": .55}]}
    national = Counter({(1, 2, 3): 10, (1, 3, 4): 9})
    venues = defaultdict(Counter, {"07": Counter({(1, 3, 4): 8, (1, 2, 3): 1})})
    result = select(summary, "07", (national, venues))
    assert result["lanes"] == [1, 3]
    assert result["tickets"][0] == "134"
    assert len(result["tickets"]) == len(set(result["tickets"])) == 8
    assert len(result["tickets12"]) == len(set(result["tickets12"])) == 12
    assert len(result["tickets24"]) == len(set(result["tickets24"])) == 24
    assert set(result["tickets"]) <= set(result["tickets12"]) <= set(result["tickets24"])
    assert result["tickets"] == result["tickets12"][:8]
    assert all(set("13").issubset(ticket) and set(ticket).issubset("1234") for ticket in result["tickets"])
    assert select(summary, "07", (Counter(), defaultdict(Counter))) is None
    cut = datetime.fromisoformat("2026-12-12T12:00:00+09:00")
    now = cut.replace(minute=50, hour=11)
    def sample(minute, value):
        stamp = now.replace(minute=minute).isoformat()
        odds = {"-".join(t): 10.0 for t in result["tickets12"]}
        odds["4-3-1"] = value
        page = dict(source="https://www.boatrace.jp/owpc/pc/race/odds3t?hd=20261212&jcd=07&rno=1",
                    deadline=cut.isoformat(), fetched_at=stamp, publisher_at=stamp,
                    status="saved", matrix_complete=True, odds=odds)
        return dict(deadline=cut.isoformat(), slot=60-minute, pages={"odds3t": page})
    def choose(*records, at=now):
        return high_odds_axis(summary, "07-01", (national, venues), records, cut, at)
    ranked = choose(sample(45, 1), sample(50, 90), sample(52, 2))
    assert ranked["tickets"] == ["431"] + [t for t in result["tickets12"] if t != "431"][:7]
    assert ranked["tickets"] == ranked["tickets12"][:8]
    assert ranked["tickets24"] == result["tickets24"] and ranked["lanes"] == result["lanes"]
    assert not choose() and not choose(sample(50, float("nan")))
    assert not choose(sample(50, 90), at=cut)
    bad = sample(50, 90)
    del bad["pages"]["odds3t"]["odds"]["1-3-4"]
    assert not choose(bad)
    assert choose(bad, sample(45, 1))["odds_slot"] == 15
    print("PASS: high odds, tie order, snapshot timing and incomplete quotes")
    print("PASS: axis correction, ranking, eight unique tickets, exclusion and missing history")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        selftest()
