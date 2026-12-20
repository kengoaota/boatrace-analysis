"""Venue-by-lane axis research using article priors and saved official results.

Research-only. Article values are long-term reference priors, not labels or rules.
All validation predictions use preceding days only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

LIVE_REF = "origin/boatrace-live"
ARTICLE_URL = "https://kyoutei-navi.com/category/place/"
ARTICLE_PERIOD = "2021-01-01/2025-12-31"
ARTICLE_PRIOR_STRENGTH = 50
GLOBAL_PRIOR_STRENGTH = 50

VENUES = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島",
    "05": "多摩川", "06": "浜名湖", "07": "蒲郡", "08": "常滑",
    "09": "津", "10": "三国", "11": "びわこ", "12": "住之江",
    "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島",
    "17": "宮島", "18": "徳山", "19": "下関", "20": "若松",
    "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村",
}

ARTICLE_WIN_PCT = {
    "01": [52.4, 12.9, 13.0, 12.6, 7.2, 2.0],
    "02": [43.8, 15.8, 16.2, 14.6, 6.9, 2.6],
    "03": [46.1, 18.3, 14.4, 12.1, 6.6, 3.0],
    "04": [45.1, 17.4, 13.9, 12.9, 7.6, 3.3],
    "05": [52.9, 15.1, 12.6, 11.3, 6.4, 1.7],
    "06": [52.5, 14.8, 14.0, 10.4, 6.6, 1.7],
    "07": [55.3, 12.1, 12.7, 12.2, 6.0, 1.6],
    "08": [57.6, 12.1, 10.9, 11.0, 6.6, 1.9],
    "09": [57.1, 14.1, 11.8, 9.9, 5.4, 1.6],
    "10": [54.1, 15.6, 14.1, 9.7, 5.2, 1.3],
    "11": [54.4, 14.5, 13.1, 10.7, 5.6, 1.7],
    "12": [58.6, 13.8, 11.6, 9.5, 5.0, 1.4],
    "13": [59.2, 11.9, 11.8, 9.8, 5.5, 1.7],
    "14": [48.1, 15.7, 14.8, 11.7, 7.7, 2.1],
    "15": [56.4, 13.9, 11.8, 10.3, 5.7, 2.0],
    "16": [55.9, 13.3, 12.2, 10.6, 5.9, 2.0],
    "17": [56.8, 12.5, 12.5, 9.8, 6.4, 1.9],
    "18": [63.0, 13.5, 9.4, 8.4, 4.6, 1.1],
    "19": [60.5, 11.6, 10.5, 9.5, 5.6, 2.2],
    "20": [57.3, 12.4, 11.9, 10.4, 6.0, 1.9],
    "21": [61.2, 10.7, 10.7, 10.5, 5.2, 1.7],
    "22": [55.3, 15.4, 14.9, 9.4, 4.1, 1.0],
    "23": [55.0, 14.6, 12.7, 10.4, 5.8, 1.6],
    "24": [62.7, 12.2, 10.8, 8.5, 4.5, 1.3],
}

DEFAULT_TOP2 = {1: 0.70, 2: 0.43, 3: 0.35, 4: 0.29, 5: 0.17, 6: 0.07}
DEFAULT_TOP3 = {1: 0.82, 2: 0.60, 3: 0.51, 4: 0.44, 5: 0.29, 6: 0.14}


def git_json(ref: str, path: str):
    run = subprocess.run(
        ["git", "show", f"{ref}:{path}"], capture_output=True, text=True, check=False
    )
    return json.loads(run.stdout) if run.returncode == 0 else None


def parse_finish(result):
    if not isinstance(result, dict) or result.get("status") != "confirmed":
        return None
    positions = {}
    symbols = {"１": 1, "２": 2, "３": 3, "４": 4, "５": 5, "６": 6}
    for table in result.get("tables", []):
        if not table or not isinstance(table, list):
            continue
        header = table[0] if isinstance(table[0], list) else []
        if "着" not in header or "枠" not in header:
            continue
        for row in table[1:]:
            if not isinstance(row, list) or len(row) < 2:
                continue
            finish = symbols.get(str(row[0]).strip())
            lane_match = re.search(r"[1-6]", str(row[1]))
            if finish and lane_match:
                positions[int(lane_match.group())] = finish
        break
    return positions if len(positions) == 6 else None


def date_range(start, end):
    return [
        (start + dt.timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]


def day_results(day):
    schedule = git_json(LIVE_REF, f"live/{day}/schedule.json") or {}
    rows = []
    for key in sorted(schedule.get("races", {})):
        venue = key.split("-", 1)[0]
        if venue not in VENUES:
            continue
        result = git_json(LIVE_REF, f"live/{day}/results/{key}.json")
        finish = parse_finish(result)
        if finish:
            rows.append({"key": key, "venue": venue, "finish": finish})
    return rows


def blank():
    return {"n": 0, "wins": 0, "top2": 0, "top3": 0}


def add_race(venue_stats, global_stats, venue, finish):
    for lane, position in finish.items():
        for target in (venue_stats[venue][lane], global_stats[lane]):
            target["n"] += 1
            target["wins"] += int(position == 1)
            target["top2"] += int(position <= 2)
            target["top3"] += int(position <= 3)


def global_rate(global_stats, lane, field, default):
    row = global_stats[lane]
    return row[field] / row["n"] if row["n"] else default[lane]


def lane_score(venue_stats, global_stats, venue, lane):
    row = venue_stats[venue][lane]
    n = row["n"]
    article = ARTICLE_WIN_PCT[venue][lane - 1] / 100.0
    win = (row["wins"] + ARTICLE_PRIOR_STRENGTH * article) / (
        n + ARTICLE_PRIOR_STRENGTH
    )
    top2_prior = global_rate(global_stats, lane, "top2", DEFAULT_TOP2)
    top3_prior = global_rate(global_stats, lane, "top3", DEFAULT_TOP3)
    top2 = (row["top2"] + GLOBAL_PRIOR_STRENGTH * top2_prior) / (
        n + GLOBAL_PRIOR_STRENGTH
    )
    top3 = (row["top3"] + GLOBAL_PRIOR_STRENGTH * top3_prior) / (
        n + GLOBAL_PRIOR_STRENGTH
    )
    return {
        "lane": lane,
        "sample": n,
        "article_win_pct": round(article * 100, 2),
        "recent_win_pct": round(100 * row["wins"] / n, 2) if n else None,
        "recent_top2_pct": round(100 * row["top2"] / n, 2) if n else None,
        "recent_top3_pct": round(100 * row["top3"] / n, 2) if n else None,
        "shrunk_win_pct": round(win * 100, 2),
        "shrunk_top2_pct": round(top2 * 100, 2),
        "shrunk_top3_pct": round(top3 * 100, 2),
        "axis2_score": round(100 * (0.35 * win + 0.65 * top2), 2),
        "axis3_score": round(100 * (0.20 * win + 0.30 * top2 + 0.50 * top3), 2),
    }


def prediction(venue_stats, global_stats, venue):
    rows = [lane_score(venue_stats, global_stats, venue, lane) for lane in range(1, 7)]
    first = sorted(rows, key=lambda row: (-row["shrunk_win_pct"], row["lane"]))
    axis2 = sorted(rows, key=lambda row: (-row["axis2_score"], row["lane"]))
    axis3 = sorted(rows, key=lambda row: (-row["axis3_score"], row["lane"]))
    article = sorted(
        range(1, 7), key=lambda lane: (-ARTICLE_WIN_PCT[venue][lane - 1], lane)
    )
    return rows, first, axis2, axis3, article


def metric_blank():
    return {
        "races": 0,
        "first_axis_hits": 0,
        "axis_pair_both_top2": 0,
        "axis_pair_both_top3": 0,
    }


def evaluate(target, predicted_first, predicted_pair, finish):
    target["races"] += 1
    winner = next(lane for lane, position in finish.items() if position == 1)
    target["first_axis_hits"] += int(winner == predicted_first)
    target["axis_pair_both_top2"] += int(all(finish[lane] <= 2 for lane in predicted_pair))
    target["axis_pair_both_top3"] += int(all(finish[lane] <= 3 for lane in predicted_pair))


def pct(value, total):
    return round(100 * value / total, 2) if total else None


def with_rates(row):
    return dict(
        row,
        first_axis_hit_pct=pct(row["first_axis_hits"], row["races"]),
        axis_pair_both_top2_pct=pct(row["axis_pair_both_top2"], row["races"]),
        axis_pair_both_top3_pct=pct(row["axis_pair_both_top3"], row["races"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-06")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/venue_lane_axis_research_v1.json")
    args = parser.parse_args()

    daily = {
        day: day_results(day)
        for day in date_range(dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end))
    }
    daily = {day: rows for day, rows in daily.items() if rows}

    venue_stats = defaultdict(lambda: defaultdict(blank))
    global_stats = defaultdict(blank)
    model_eval = metric_blank()
    article_eval = metric_blank()
    by_venue_model = defaultdict(metric_blank)
    by_venue_article = defaultdict(metric_blank)
    daily_eval = []

    for day in sorted(daily):
        day_model = metric_blank()
        day_article = metric_blank()
        cached = {}
        for race in daily[day]:
            venue = race["venue"]
            if venue not in cached:
                cached[venue] = prediction(venue_stats, global_stats, venue)
            _, first, axis2, _, article = cached[venue]
            model_first = first[0]["lane"]
            model_pair = [row["lane"] for row in axis2[:2]]
            article_first = article[0]
            article_pair = article[:2]
            evaluate(model_eval, model_first, model_pair, race["finish"])
            evaluate(article_eval, article_first, article_pair, race["finish"])
            evaluate(day_model, model_first, model_pair, race["finish"])
            evaluate(day_article, article_first, article_pair, race["finish"])
            evaluate(by_venue_model[venue], model_first, model_pair, race["finish"])
            evaluate(by_venue_article[venue], article_first, article_pair, race["finish"])
        daily_eval.append({
            "day": day,
            "model": with_rates(day_model),
            "article_only": with_rates(day_article),
        })
        # Update only after the whole day: same-day outcomes never alter predictions.
        for race in daily[day]:
            add_race(venue_stats, global_stats, race["venue"], race["finish"])

    venues = {}
    for venue, name in VENUES.items():
        rows, first, axis2, axis3, article = prediction(
            venue_stats, global_stats, venue
        )
        venues[venue] = {
            "name": name,
            "sample_races": max((row["sample"] for row in rows), default=0),
            "lanes": rows,
            "first_axis_order": [row["lane"] for row in first],
            "exacta_axis_pair": [row["lane"] for row in axis2[:2]],
            "trifecta_axis_pair": [row["lane"] for row in axis3[:2]],
            "article_only_order": article,
            "forward_model": with_rates(by_venue_model[venue]),
            "forward_article_only": with_rates(by_venue_article[venue]),
        }

    model = with_rates(model_eval)
    article = with_rates(article_eval)
    first_lift = (
        model["first_axis_hit_pct"] - article["first_axis_hit_pct"]
        if model["first_axis_hit_pct"] is not None else None
    )
    top3_lift = (
        model["axis_pair_both_top3_pct"] - article["axis_pair_both_top3_pct"]
        if model["axis_pair_both_top3_pct"] is not None else None
    )
    eligible = (
        model["races"] >= 500
        and first_lift is not None and first_lift >= 2.0
        and top3_lift is not None and top3_lift >= 2.0
    )
    report = {
        "policy": "venue-lane-axis-shrinkage-v1",
        "research_only": True,
        "production_changed": False,
        "source": {
            "url": ARTICLE_URL,
            "period": ARTICLE_PERIOD,
            "use": "venue/lane first-place reference prior only",
        },
        "data_range": [args.start, args.end],
        "available_days": sorted(daily),
        "confirmed_races": model["races"],
        "prior_strength": {
            "article_first_place_pseudo_races": ARTICLE_PRIOR_STRENGTH,
            "national_top2_top3_pseudo_races": GLOBAL_PRIOR_STRENGTH,
        },
        "score_definition": {
            "exacta_axis": "35% shrunk win + 65% shrunk top-two",
            "trifecta_axis": "20% shrunk win + 30% shrunk top-two + 50% shrunk top-three",
        },
        "forward_validation": {
            "model": model,
            "article_only": article,
            "first_axis_lift_pp": round(first_lift, 2) if first_lift is not None else None,
            "axis_pair_top3_lift_pp": round(top3_lift, 2) if top3_lift is not None else None,
            "daily": daily_eval,
        },
        "venues": venues,
        "adoption_gate": {
            "minimum_forward_races": 500,
            "minimum_first_axis_lift_pp": 2.0,
            "minimum_axis_pair_top3_lift_pp": 2.0,
            "eligible_as_axis_feature": eligible,
            "decision": "manual_review_required" if eligible else "research_continue",
        },
        "limitations": [
            "Article statistics are external reference values and may use different race inclusion rules.",
            "Recent per-venue samples are shrunk to avoid reacting to short-term noise.",
            "Wind, tide, exhibition, racer and motor information remain race-specific features.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "days": len(daily),
        "races": model["races"],
        "model": model,
        "article_only": article,
        "gate": report["adoption_gate"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
