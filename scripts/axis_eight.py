"""Prior-day counts and saved 2 percentage point / zero-exclusion forecasts."""
import json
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
    print("PASS: axis correction, ranking, eight unique tickets, exclusion and missing history")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        selftest()
