#!/usr/bin/env python3
"""Convert archived live exacta snapshots into reproducible, research-only CSVs.

This is an EXACTA MARKET PROXY, not x20 model probability validation.
Uses only pre-cutoff exacta_market_15m candidates; no imputation.
Realized result payout (not historical displayed odds) is used for settlement.
"""
import argparse
import csv
import json
from pathlib import Path

def extract_result(doc):
    if doc.get("status") != "confirmed":
        return None
    for table in doc.get("tables", []):
        for row in table:
            if len(row) >= 3 and row[0] == "2連単":
                pair = "".join(c for c in str(row[1]) if c in "123456")
                payout = "".join(c for c in str(row[2]) if c.isdigit())
                if len(pair) == 2 and payout:
                    return pair, int(payout)
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live-root", type=Path, required=True)
    p.add_argument("--start", default="2026-12-14")
    p.add_argument("--end", default="2026-12-24")
    p.add_argument("--output-dir", type=Path, default=Path("research/input"))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    races, candidates = [], []
    days, rejected, no_candidates = 0, 0, 0
    for day in sorted(a.live_root.glob("20??-??-??")):
        if not a.start <= day.name <= a.end:
            continue
        latest = day / "exacta_latest.json"
        results = day / "results"
        if not latest.exists() or not results.is_dir():
            continue
        days += 1
        document = json.loads(latest.read_text(encoding="utf-8"))
        by_key = {}
        for r in document.get("races", []):
            key = r.get("key")
            if isinstance(key, str):
                by_key.setdefault(key, []).append(r)
        for result_path in sorted(results.glob("??-??.json")):
            parsed = extract_result(json.loads(result_path.read_text(encoding="utf-8")))
            if parsed is None:
                continue
            key = result_path.stem
            win, paid = parsed
            venue, race_id = key.split("-")
            races.append(dict(date=day.name, venue=venue, race_id=race_id,
                              winning_combination=win, winning_payout_yen=paid))
            snapshots = []
            for snapshot in by_key.get(key, []):
                method = (snapshot.get("methods") or {}).get("exacta_market_15m")
                if not isinstance(method, dict):
                    continue
                timestamp = method.get("calculated_at") or snapshot.get("calculated_at")
                cutoff = snapshot.get("cutoff")
                source_at = method.get("exacta_odds_at") or method.get("source_odds_at") or snapshot.get("odds_at")
                if not timestamp or not cutoff or timestamp >= cutoff:
                    rejected += 1
                    continue
                if source_at and source_at >= cutoff:
                    rejected += 1
                    continue
                snapshots.append((timestamp, method, cutoff, source_at))
            if not snapshots:
                no_candidates += 1
                continue
            # Use earliest valid snapshot, never cherry-pick after seeing outcome.
            timestamp, method, cutoff, source_at = min(snapshots, key=lambda x:x[0])
            seen = set()
            for cand in method.get("research_ranked_all", method.get("ranked", [])):
                pair = "".join(ch for ch in str(cand.get("combination") or "") if ch in "123456")
                odds = cand.get("odds")
                prob = cand.get("market_probability")
                if len(pair) != 2 or pair in seen or odds is None or prob is None:
                    continue
                try:
                    odds, prob = float(odds), float(prob)
                except (TypeError, ValueError):
                    continue
                if odds < 1 or not 0 <= prob <= 1:
                    continue
                seen.add(pair)
                candidates.append(dict(date=day.name,venue=venue,race_id=race_id,
                                       combination=pair,odds=odds,probability=prob,
                                       snapshot_at=timestamp,cutoff_at=cutoff,
                                       probability_kind="normalized_market_implied_not_calibrated",
                                       source="exacta_market_15m_proxy"))
    if not races or not candidates:
        raise SystemExit("No confirmed race/candidate pairs; cannot evaluate.")
    for name, rows, columns in [
        ("x20_races.csv", races, ["date","venue","race_id","winning_combination","winning_payout_yen"]),
        ("x20_candidates.csv", candidates, ["date","venue","race_id","combination","odds",
                                             "probability","snapshot_at","cutoff_at",
                                             "probability_kind","source"])
    ]:
        with (a.output_dir / name).open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=columns); w.writeheader(); w.writerows(rows)
    meta=dict(source="exacta_market_15m_proxy", not_x20_model=True,
              calibrated_probability=False, days=days, races=len(races),
              candidates=len(candidates), races_without_15m_snapshot=no_candidates,
              rejected_late_snapshot=rejected,
              warning="Results are an uncalibrated market proxy, NOT x20 improvement evidence.")
    (a.output_dir / "source_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta))

if __name__=="__main__":
    main()
