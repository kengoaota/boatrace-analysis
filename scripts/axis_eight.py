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
    return {"policy": "venue-2pp-zero-excluded-v1", "lanes": chosen["lanes"],
            "probability": chosen["probability"],
            "tickets": ["".join(map(str, order)) for order in orders[:8]]}
