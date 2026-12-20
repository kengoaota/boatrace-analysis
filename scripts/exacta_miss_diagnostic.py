"""Diagnose exacta top-five misses across all frozen source methods."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path

import exacta_hit_rate_optimizer as hit


def date_range(start, end):
    return [
        (start + dt.timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-14")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/exacta_miss_diagnostic_v1.json")
    args = parser.parse_args()

    totals = Counter()
    miss_first = Counter()
    recover_source = Counter()
    union_sizes = Counter()
    daily = {}

    for day in date_range(
        dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    ):
        market = hit.common.git_json(
            hit.LIVE_REF, f"live/{day}/exacta_latest.json"
        ) or {}
        x20 = hit.common.git_json(
            hit.INDEPENDENT_REF, f"{day}/x20_latest.json"
        ) or {}
        x20_by_key = {
            str(row.get("key")): row
            for row in x20.get("races", [])
            if isinstance(row, dict)
        }
        day_count = Counter()
        for race in market.get("races", []):
            key = str(race.get("key", ""))
            outcome = hit.common.exacta_result(day, key)
            if not outcome:
                continue
            winning, _ = outcome
            sources = hit.source_maps(race, x20_by_key)
            baseline = hit.tickets_for("baseline_exacta_market", sources)
            if len(baseline) != 5:
                continue
            union = set().union(*(set(values) for values in sources.values()))
            present = [
                name for name, values in sources.items() if winning in values
            ]
            totals["settled"] += 1
            day_count["settled"] += 1
            union_sizes[len(union)] += 1
            if winning in baseline:
                totals["baseline_hits"] += 1
                day_count["baseline_hits"] += 1
                continue
            totals["baseline_misses"] += 1
            day_count["baseline_misses"] += 1
            miss_first[winning.split("-", 1)[0]] += 1
            if winning in union:
                totals["recoverable_misses"] += 1
                day_count["recoverable_misses"] += 1
                for name in present:
                    recover_source[name] += 1
                if len(present) == 1:
                    recover_source[f"exclusive:{present[0]}"] += 1
            else:
                totals["unrecoverable_misses"] += 1
                day_count["unrecoverable_misses"] += 1
        if day_count["settled"]:
            daily[day] = dict(day_count)

    settled = totals["settled"]
    misses = totals["baseline_misses"]
    union_hits = totals["baseline_hits"] + totals["recoverable_misses"]
    report = {
        "policy": "exacta-top5-miss-diagnostic-v1",
        "scope": "all frozen forecasts with confirmed results; no filtering",
        "date_range": [args.start, args.end],
        "counts": dict(totals),
        "baseline_hit_pct": round(100 * totals["baseline_hits"] / settled, 2)
        if settled else None,
        "union_oracle_hit_pct": round(100 * union_hits / settled, 2)
        if settled else None,
        "recoverable_share_of_misses_pct": round(
            100 * totals["recoverable_misses"] / misses, 2
        ) if misses else None,
        "unrecoverable_share_of_misses_pct": round(
            100 * totals["unrecoverable_misses"] / misses, 2
        ) if misses else None,
        "miss_winner_first_lane": dict(sorted(miss_first.items())),
        "recoverable_by_source": dict(sorted(recover_source.items())),
        "candidate_union_size_distribution": dict(
            sorted(union_sizes.items())
        ),
        "daily": daily,
        "decision_rule": {
            "selector_research": "continue only if recoverable share is material",
            "candidate_generation_research": "priority when winner is outside every source top five",
        },
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
