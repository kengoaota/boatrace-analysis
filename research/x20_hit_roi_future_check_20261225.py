#!/usr/bin/env python3
"""Independent post-12/24 check for saved x20 rank choices.

The rank is fixed before this date. This reports hit rate and ROI first;
payout concentration is supplementary context, not an automatic rejection.
Research-only: no production data or logic is changed.
"""
import argparse
import json
from pathlib import Path

from x20_saved_rank_ablation_20261225 import get_rows, evaluate

RANKS = {
    "rank1": (0,),
    "rank2": (1,),
    "rank3": (2,),
    "rank4": (3,),
    "rank5": (4,),
    "top5": (0, 1, 2, 3, 4),
}


def payout_concentration(rows, subset):
    payouts = []
    for row in rows:
        picks = [row["tickets"][i] for i in subset if i < len(row["tickets"])]
        if row["actual"] in picks:
            payouts.append(row["win_payout_yen"])
    payouts.sort(reverse=True)
    total = sum(payouts)
    return {
        "payout_total_yen": total,
        "top1_yen": sum(payouts[:1]),
        "top3_yen": sum(payouts[:3]),
        "top5_yen": sum(payouts[:5]),
        "top1_share_pct": round(100 * sum(payouts[:1]) / total, 3) if total else None,
        "top3_share_pct": round(100 * sum(payouts[:3]) / total, 3) if total else None,
        "top5_share_pct": round(100 * sum(payouts[:5]) / total, 3) if total else None,
        "winning_payouts_desc": payouts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    rows, missing = get_rows(args.source_root, "2026-12-25", "2026-12-25")
    if not rows:
        raise SystemExit("No settled saved x20 rows for 2026-12-25")

    metrics = {}
    for name, subset in RANKS.items():
        metrics[name] = {
            **evaluate(rows, subset),
            "payout_concentration": payout_concentration(rows, subset),
        }

    result = {
        "status": "retrospective_research_only",
        "date": "2026-12-25",
        "source": "genuine_saved_x20_exacta_top5",
        "selection_locked_before_date": True,
        "priority_metrics": ["hit_rate_pct", "roi_pct"],
        "high_payout_dependence_is_context_not_auto_rejection": True,
        "records": len(rows),
        "missing_days": missing,
        "metrics": metrics,
        "no_production_change": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "date": result["date"],
        "records": result["records"],
        "metrics": {
            name: {
                "races": value["races"],
                "hits": value["hits"],
                "hit_rate_pct": value["hit_rate_pct"],
                "roi_pct": value["roi_pct"],
                "profit_yen": value["profit_yen"],
                "top3_share_pct": value["payout_concentration"]["top3_share_pct"],
            }
            for name, value in metrics.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
