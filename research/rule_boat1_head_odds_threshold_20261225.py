#!/usr/bin/env python3
"""Research-only rule audit: buy the leading 1-head exacta when its odds >= threshold.

No production files are changed. The rule is evaluated from pre-cutoff saved
exacta_latest.json and confirmed same-day results only.
"""
from __future__ import annotations
import argparse, json, re, unicodedata
from collections import defaultdict
from pathlib import Path

DATES = [f"2026-12-{d:02d}" for d in range(1, 26)]
THRESHOLDS = (3.0, 3.5, 4.0, 5.0)


def load(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def stamp_key(value):
    return str(value or "").replace("-", "").replace(" ", "")


def settlement(path, combo):
    raw = load(path, {})
    if not isinstance(raw, dict) or raw.get("status") != "confirmed":
        return None
    winners = {}
    for table in raw.get("tables") or []:
        if not table:
            continue
        market = ""
        for row in table:
            cells = [unicodedata.normalize("NFKC", str(x)).strip() for x in row]
            if not cells:
                continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝", cells[0]):
                market = cells.pop(0)
            elif not cells[0]:
                cells.pop(0)
            if market != "2連単" or len(cells) < 2:
                continue
            nums = re.findall(r"[1-6]", cells[0])
            paid = re.sub(r"[^0-9]", "", cells[1])
            if len(nums) == len(set(nums)) == 2 and paid:
                winners["".join(nums)] = int(paid)
    if not winners:
        return None
    return winners.get(combo, 0)


def row_from_race(race, method):
    methods = race.get("methods") if isinstance(race, dict) else None
    item = methods.get(method) if isinstance(methods, dict) else None
    ranked = item.get("ranked") if isinstance(item, dict) else None
    if not isinstance(ranked, list):
        return None
    for row in ranked:
        if not isinstance(row, dict):
            continue
        combo = stamp_key(row.get("combination"))
        if len(combo) != 2 or combo[0] != "1" or combo[1] == "1":
            continue
        try:
            odds = float(row.get("odds"))
        except (TypeError, ValueError):
            continue
        if odds <= 0:
            continue
        return combo, odds, row
    return None


def evaluate(rows, threshold):
    selected = [r for r in rows if r["odds"] >= threshold]
    hits = sum(r["actual"] == r["combo"] for r in selected)
    payout = sum(r["payout"] for r in selected if r["actual"] == r["combo"])
    stake = len(selected) * 100
    by_day, by_venue = defaultdict(list), defaultdict(list)
    for row in selected:
        by_day[row["date"]].append(row)
        by_venue[row["venue"]].append(row)

    def metrics(group):
        stake_g = len(group) * 100
        hits_g = sum(r["actual"] == r["combo"] for r in group)
        payout_g = sum(r["payout"] for r in group if r["actual"] == r["combo"])
        return {
            "races": len(group),
            "hits": hits_g,
            "hit_rate_pct": round(100 * hits_g / len(group), 3) if group else None,
            "stake_yen": stake_g,
            "payout_yen": payout_g,
            "profit_yen": payout_g - stake_g,
            "roi_pct": round(100 * payout_g / stake_g, 3) if stake_g else None,
        }

    payouts = sorted((r["payout"] for r in selected if r["actual"] == r["combo"]), reverse=True)
    return {
        **metrics(selected),
        "condition_rate_pct": round(100 * len(selected) / len(rows), 3) if rows else None,
        "total_evaluable_races": len(rows),
        "roi_without_top1_pct": round(100 * (payout - sum(payouts[:1])) / stake, 3) if stake else None,
        "roi_without_top3_pct": round(100 * (payout - sum(payouts[:3])) / stake, 3) if stake else None,
        "by_date": {k: metrics(v) for k, v in sorted(by_day.items())},
        "by_venue": {k: metrics(v) for k, v in sorted(by_venue.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--start", default="2026-12-01")
    ap.add_argument("--end", default="2026-12-25")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    methods = ("exacta_market", "trifecta_market_marginal",
               "exacta_market_15m", "trifecta_market_marginal_15m")
    rows_by_method = defaultdict(list)
    missing = defaultdict(int)

    for date in DATES:
        if not args.start <= date <= args.end:
            continue
        day = args.root / date
        latest = load(day / "exacta_latest.json", {})
        races = latest.get("races") if isinstance(latest, dict) else None
        if not isinstance(races, list):
            missing["exacta_latest"] += 1
            continue
        for race in races:
            if not isinstance(race, dict):
                continue
            key = race.get("key")
            if not key:
                continue
            result = settlement(day / "results" / f"{key}.json", "")
            if result is None:
                missing["unsettled_or_unparseable"] += 1
                continue
            raw = load(day / "results" / f"{key}.json", {})
            actual = ""
            # Re-read the result through the same table parser by checking all
            # 30 exacta combinations; this avoids relying on a mutable result field.
            for a in "123456":
                for b in "123456":
                    if a == b:
                        continue
                    value = settlement(day / "results" / f"{key}.json", a + b)
                    if value:
                        actual = a + b
                        actual_payout = value
                        break
                if actual:
                    break
            if not actual:
                missing["actual_exacta"] += 1
                continue
            for method in methods:
                selected = row_from_race(race, method)
                if not selected:
                    continue
                combo, odds, source = selected
                rows_by_method[method].append({
                    "date": date, "venue": str(key).split("-")[0], "key": key,
                    "combo": combo, "odds": odds, "actual": actual,
                    "payout": actual_payout if actual == combo else 0,
                    "calculated_at": race.get("calculated_at"),
                    "cutoff": race.get("cutoff"),
                })

    report = {
        "status": "research_only",
        "rule": "buy the highest-ranked saved 1-head exacta when its pre-cutoff odds >= threshold",
        "thresholds": list(THRESHOLDS),
        "date_range": [args.start, args.end],
        "methods": {
            method: {str(t): evaluate(rows, t) for t in THRESHOLDS}
            for method, rows in sorted(rows_by_method.items())
        },
        "source_rows": {method: len(rows) for method, rows in sorted(rows_by_method.items())},
        "missing": dict(missing),
        "production_change": False,
        "note": "This is a 2T exacta rule. It does not mean the 1号艇単勝オッズ rule; that requires a separate single-win odds book.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        method: {
            str(t): {k: data[k] for k in ("races", "condition_rate_pct", "hit_rate_pct", "roi_pct", "profit_yen")}
            for t, data in values.items()
        } for method, values in report["methods"].items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
