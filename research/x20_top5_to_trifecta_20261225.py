#!/usr/bin/env python3
"""Research-only conversion of saved x20 exacta top-five picks to trifecta.

The third boat is taken from the pre-cutoff saved flexible trifecta reference
(current method, falling back to previous). This is a one-third-candidate
proxy because the research branch does not yet contain the production
third-place candidate list. Normal and reversed exacta order are evaluated
separately. No production change.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from x20_saved_rank_ablation_20261225 import get_rows


def load_third_candidates(live_root, dates):
    out = {}
    missing = []
    for date in dates:
        path = live_root / "live" / date / "flexible_market_trifecta_latest.json"
        if not path.exists():
            missing.append(date)
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        for race in obj.get("races") or []:
            if not isinstance(race, dict):
                continue
            key = str(race.get("key") or "")
            cutoff = race.get("cutoff")
            methods = race.get("methods") or {}
            current = methods.get("current") or {}
            previous = methods.get("previous") or {}
            chosen = current if current.get("combination") else previous
            combo = str(chosen.get("combination") or "").replace("-", "")
            recorded = chosen.get("source_at") or race.get("calculated_at")
            if len(combo) != 3 or not combo.isdigit():
                continue
            if len(set(combo)) != 3:
                continue
            if not cutoff or not recorded or recorded >= cutoff:
                continue
            out[(date, key)] = {
                "third": combo[2],
                "combination": combo,
                "method": "current" if chosen is current else "previous",
                "calculated_at": recorded,
                "cutoff": cutoff,
            }
    return out, missing


def result_map(live_root, dates):
    out = {}
    missing = []
    for date in dates:
        path = live_root / "live" / date / "results"
        if not path.exists():
            missing.append(date)
            continue
        for file in path.glob("*.json"):
            try:
                obj = json.loads(file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if obj.get("status") != "confirmed":
                continue
            venue, race = obj.get("venue"), obj.get("race")
            if venue is None or race is None:
                continue
            key = f"{int(venue):02d}-{int(race):02d}"
            actual = ""
            payout = 0
            for table in obj.get("tables") or []:
                if not isinstance(table, list):
                    continue
                for row in table:
                    if not isinstance(row, list) or len(row) < 2:
                        continue
                    if row[0] == "3連単":
                        actual = str(row[1]).replace("-", "").replace(" ", "")
                        raw = str(row[2]).replace("¥", "").replace(",", "").strip()
                        try:
                            payout = int(raw)
                        except ValueError:
                            payout = 0
            if len(actual) == 3 and payout >= 0:
                out[(date, key)] = {"actual": actual, "payout_yen": payout}
    return out, missing


def evaluate(rows, thirds, results, reverse=False):
    races = bets = hits = 0
    stake = payout = 0
    by_venue = defaultdict(lambda: [0, 0, 0, 0])
    winning_payouts = []
    missing_third = missing_result = invalid = 0
    for row in rows:
        ident = (row["date"], row["key"])
        third = thirds.get(ident)
        result = results.get(ident)
        if not third:
            missing_third += 1
            continue
        if not result:
            missing_result += 1
            continue
        races += 1
        tickets = []
        for exacta in row["tickets"][:5]:
            if len(exacta) != 2:
                continue
            ab = exacta[::-1] if reverse else exacta
            ticket = ab + third["third"]
            if len(set(ticket)) != 3:
                invalid += 1
                continue
            tickets.append(ticket)
        bets += len(tickets)
        stake += len(tickets) * 100
        venue = row["venue"]
        by_venue[venue][0] += 1
        by_venue[venue][1] += len(tickets) * 100
        if result["actual"] in tickets:
            hits += 1
            payout += result["payout_yen"]
            winning_payouts.append(result["payout_yen"])
            by_venue[venue][2] += result["payout_yen"]
            by_venue[venue][3] += 1
    winning_payouts.sort(reverse=True)
    top1 = sum(winning_payouts[:1])
    top3 = sum(winning_payouts[:3])
    top5 = sum(winning_payouts[:5])
    return {
        "races": races,
        "bets": bets,
        "stake_yen": stake,
        "payout_yen": payout,
        "profit_yen": payout - stake,
        "hits": hits,
        "hit_rate_race_pct": round(100 * hits / races, 3) if races else None,
        "hit_rate_ticket_pct": round(100 * hits / bets, 3) if bets else None,
        "coverage_pct": round(100 * races / len(rows), 3) if rows else None,
        "roi_pct": round(100 * payout / stake, 3) if stake else None,
        "roi_without_top1": round(100 * (payout - top1) / stake, 3) if stake else None,
        "roi_without_top3": round(100 * (payout - top3) / stake, 3) if stake else None,
        "roi_without_top5": round(100 * (payout - top5) / stake, 3) if stake else None,
        "top1_share_pct": round(100 * top1 / payout, 3) if payout else None,
        "top3_share_pct": round(100 * top3 / payout, 3) if payout else None,
        "top5_share_pct": round(100 * top5 / payout, 3) if payout else None,
        "top_winning_payouts_yen": winning_payouts[:10],
        "missing_third": missing_third,
        "missing_result": missing_result,
        "invalid_ticket": invalid,
        "venues": {
            venue: {
                "races": vals[0],
                "stake_yen": vals[1],
                "payout_yen": vals[2],
                "hits": vals[3],
                "hit_rate_pct": round(100 * vals[3] / vals[0], 3) if vals[0] else None,
                "roi_pct": round(100 * vals[2] / vals[1], 3) if vals[1] else None,
            }
            for venue, vals in sorted(by_venue.items())
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--live-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    dates = [f"2026-12-{day:02d}" for day in range(14, 26)]
    rows, missing_x20 = get_rows(args.source_root, dates[0], dates[-1])
    thirds, missing_third_days = load_third_candidates(args.live_root, dates)
    results, missing_result_days = result_map(args.live_root, dates)
    if not rows:
        raise SystemExit("No saved x20 rows")
    normal = evaluate(rows, thirds, results, reverse=False)
    reverse = evaluate(rows, thirds, results, reverse=True)
    report = {
        "status": "retrospective_research_only",
        "source": "saved_x20_top5_plus_flexible_trifecta_third_proxy",
        "dates": [dates[0], dates[-1]],
        "x20_rows": len(rows),
        "third_candidate_definition": "third digit of pre-cutoff flexible_market_trifecta current combination, fallback previous",
        "third_candidate_is_production_list": False,
        "normal_forward": normal,
        "reverse_warning": reverse,
        "missing_x20_days": missing_x20,
        "missing_third_days": missing_third_days,
        "missing_result_days": missing_result_days,
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "x20_rows": len(rows),
        "normal_forward": {k: normal[k] for k in ("races", "bets", "hits", "hit_rate_race_pct", "roi_pct", "profit_yen", "roi_without_top3")},
        "reverse_warning": {k: reverse[k] for k in ("races", "bets", "hits", "hit_rate_race_pct", "roi_pct", "profit_yen", "roi_without_top3")},
        "third_coverage_pct": round(100 * (normal["races"] / len(rows)), 3) if rows else None,\n        "venue_count": len(normal["venues"]),\n        "dates_with_rows": sorted({r["date"] for r in rows}),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
