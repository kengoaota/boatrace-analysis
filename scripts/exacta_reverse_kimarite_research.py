"""Forward-only research for 1-boat reversal exacta methods.

The four reversal candidates are 2-1, 3-1, 4-1 and 5-1. Entry statistics,
pre-cutoff exhibition data, weather and frozen market probabilities are used.
Confirmed results are used only after the day's forecasts are frozen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exacta_full30_selector as full
import exacta_hit_rate_optimizer as hit
from model import runtime as model

STAKE = 500
REVERSE_PAIRS = ("2-1", "3-1", "4-1", "5-1")
ORDERS = list(permutations(range(1, 7), 3))
PAIR_KEYS = ["%d-%d" % (a, b) for a in range(1, 7) for b in range(1, 7) if a != b]


def blank():
    return {"settled": 0, "hits": 0, "stake": 0, "revenue": 0}


def add(dst, src):
    for key in blank():
        dst[key] += src.get(key, 0)


def rates(row):
    return dict(
        row,
        hit_pct=round(100 * row["hits"] / row["settled"], 2)
        if row["settled"] else None,
        roi_pct=round(100 * row["revenue"] / row["stake"], 2)
        if row["stake"] else None,
    )


def date_range(start, end):
    return [
        (start + dt.timedelta(days=i)).isoformat()
        for i in range((end - start).days + 1)
    ]


def parse_result(result):
    if not isinstance(result, dict) or result.get("status") != "confirmed":
        return None
    winning = None
    payout = 0
    kimarite = None
    finish = {}
    actual_course = {}
    start_time = {}
    for table in result.get("tables", []):
        if not table:
            continue
        header = str(table[0][0]) if table[0] else ""
        if header == "着":
            for row in table[1:]:
                if len(row) >= 2:
                    m = re.findall(r"[1-6]", str(row[0]))
                    b = re.findall(r"[1-6]", str(row[1]))
                    if m and b:
                        finish[int(b[0])] = int(m[0])
        elif header == "スタート情報":
            for index, row in enumerate(table[1:], start=1):
                if not row:
                    continue
                m = re.match(r"\s*([1-6])\s+([.Ff0-9]+)", str(row[0]))
                if m:
                    boat = int(m.group(1))
                    actual_course[boat] = index
                    try:
                        start_time[boat] = float(m.group(2))
                    except (TypeError, ValueError):
                        start_time[boat] = None
        elif header == "勝式":
            for row in table[1:]:
                if len(row) < 3 or str(row[0]).strip() != "2連単":
                    continue
                boats = re.findall(r"[1-6]", str(row[1]))
                yen = re.sub(r"[^0-9]", "", str(row[2]))
                if len(boats) == 2 and yen:
                    winning = "%s-%s" % (boats[0], boats[1])
                    payout = int(yen)
        elif header == "決まり手":
            if len(table) > 1 and table[1]:
                kimarite = str(table[1][0]).strip()
    if not winning:
        return None
    return {
        "winning": winning,
        "payout": payout,
        "kimarite": kimarite or "unknown",
        "finish": finish,
        "actual_course": actual_course,
        "start_time": start_time,
    }


def parse_float(value):
    if value is None:
        return None
    m = re.search(r"(\d+\.\d+|\.\d+)", str(value))
    return float(m.group(1)) if m else None


def read_preview(day, key, race):
    cutoff = str(race.get("cutoff", ""))
    hhmm = cutoff[11:16].replace(":", "") if len(cutoff) >= 16 else ""
    if not hhmm:
        return None
    path = "live/%s/exhibition_live/%s/%s.json" % (day, key, hhmm)
    return hit.common.git_json(full.LIVE_REF, path) or None


def read_entry(day, key):
    return hit.common.git_json(
        full.LIVE_REF, "live/%s/morning_entries/%s.json" % (day, key)
    ) or {}


def recovered_reference_sources(prediction):
    """Recover a pre-cutoff entry-only distribution when raw entry JSON is absent.

    The saved reference contains unordered trio probabilities. We distribute each
    trio equally over its six orders to obtain a conservative exacta marginal.
    This is explicitly marked as recovered and is never written to production.
    """
    if not isinstance(prediction, dict):
        return {}
    entry_ref = prediction.get("entry_only_reference")
    if not isinstance(entry_ref, dict) or entry_ref.get("odds_used"):
        return {}
    try:
        cutoff = dt.datetime.fromisoformat(str(entry_ref["cutoff"]))
        timestamps = [entry_ref.get("entry_at"), entry_ref.get("calculated_at")]
        holder_for_time = prediction.get("odds_free_trifecta")
        if isinstance(holder_for_time, dict):
            timestamps.append(holder_for_time.get("calculated_at"))
            timestamps.append(holder_for_time.get("exhibition_at"))
        if any(value and dt.datetime.fromisoformat(str(value)) > cutoff for value in timestamps):
            return {}
    except (KeyError, TypeError, ValueError):
        return {}
    holder = prediction.get("odds_free_trifecta")
    arrays = holder.get("expert_trio_probabilities") if isinstance(holder, dict) else None
    if isinstance(arrays, dict):
        arrays = list(arrays.values())
    if not isinstance(arrays, list) or not arrays:
        return {}
    if isinstance(arrays[0], (int, float)):
        arrays = [arrays]
    arrays = [
        [float(value) for value in row]
        for row in arrays
        if isinstance(row, list) and len(row) == len(model.COMBOS)
    ]
    if not arrays:
        return {}
    pair = {key: 0.0 for key in PAIR_KEYS}
    for combo, probability in zip(model.COMBOS, zip(*arrays)):
        value = sum(probability) / len(probability)
        for order in permutations(combo):
            pair["%d-%d" % (order[0], order[1])] += value / 6.0
    pair = normalized(pair)
    return {
        "model_base": pair,
        "_feature_flags": {
            "entry": False,
            "entry_reference": True,
            "exhibition": False,
            "weather": False,
            "history_rows": 0,
        },
    }


def weight_for(weights, dimension, preferred):
    names = [preferred] + sorted(weights)
    for name in names:
        value = weights.get(name)
        shape = getattr(value, "shape", ())
        if len(shape) == 2 and shape[1] == dimension:
            return value, name
    return None, None


def pair_probabilities(x, weights):
    if x is None or weights is None:
        return {}
    try:
        ordered = model.ordered_probabilities(x, weights)
    except (TypeError, ValueError, IndexError, FloatingPointError):
        return {}
    if len(ordered) != len(ORDERS) or not all(math.isfinite(float(v)) for v in ordered):
        return {}
    out = {key: 0.0 for key in PAIR_KEYS}
    for order, probability in zip(ORDERS, ordered):
        out["%d-%d" % (order[0], order[1])] += float(probability)
    total = sum(out.values())
    return {key: value / total for key, value in out.items()} if total > 0 else {}


def normalized(values):
    total = sum(max(float(v), 0.0) for v in values.values())
    return {key: max(float(value), 0.0) / total for key, value in values.items()} if total else {}


def model_pair_sources(entry, exhibition, venue, weights, history):
    boats = model.boat_data(entry)
    if set(boats) != set(range(1, 7)):
        return {}
    preview = (
        exhibition.get("pages", {})
        .get("beforeinfo", {})
        .get("preview", {})
    ) if isinstance(exhibition, dict) else {}
    if not isinstance(preview, dict) or len(preview.get("boats", [])) != 6:
        preview = None
    weather = (0.0, 0.0, None)
    if preview:
        raw_weather = preview.get("weather", {}) or {}
        try:
            wind = float(raw_weather.get("wind_m_s") or 0.0)
            wave = float(raw_weather.get("wave_cm") or 0.0)
        except (TypeError, ValueError):
            wind, wave = 0.0, 0.0
        weather = (wind, wave, None)
    try:
        ba, ex, full_x = model.features(
            boats, int(venue), history or {}, preview, weather
        )
    except (TypeError, ValueError, KeyError, IndexError, FloatingPointError):
        return {}
    out = {}
    base_w, base_name = weight_for(weights, ba.shape[1], "late_base_global")
    ex_w, ex_name = weight_for(
        weights, ex.shape[1] if ex is not None else -1,
        "late_exhibition_%s" % venue,
    )
    full_w, full_name = weight_for(
        weights, full_x.shape[1] if full_x is not None else -1,
        "odds_full_global",
    )
    if base_w is not None:
        out["model_base"] = pair_probabilities(ba, base_w)
    if ex is not None and ex_w is not None:
        out["model_exhibition"] = pair_probabilities(ex, ex_w)
    if full_x is not None and full_w is not None:
        out["model_weather_exhibition"] = pair_probabilities(full_x, full_w)
    out["_weights"] = {
        "base": base_name,
        "exhibition": ex_name,
        "weather_exhibition": full_name,
    }
    out["_feature_flags"] = {
        "entry": True,
        "exhibition": bool(ex is not None),
        "weather": bool(full_x is not None),
        "history_rows": sum(len(value) for value in (history or {}).values()),
    }
    out["_preview"] = preview
    return out


def blend_sources(sources, model_weight, market_weight):
    models = [
        sources.get("model_base", {}),
        sources.get("model_exhibition", {}),
        sources.get("model_weather_exhibition", {}),
    ]
    available = [normalized(x) for x in models if x]
    market = normalized(sources.get("market", {}))
    score = {key: 0.0 for key in PAIR_KEYS}
    if available:
        for values in available:
            for key, value in values.items():
                score[key] += model_weight * value / len(available)
    if market:
        for key, value in market.items():
            score[key] += market_weight * value
    return sorted(score, key=lambda key: (-score[key], key))


def tickets_for(name, sources):
    if name == "model_base":
        return sorted(sources.get("model_base", {}), key=lambda k: (-sources["model_base"][k], k))[:5]
    if name == "model_exhibition":
        return sorted(sources.get("model_exhibition", {}), key=lambda k: (-sources["model_exhibition"][k], k))[:5]
    if name == "model_weather_exhibition":
        return sorted(sources.get("model_weather_exhibition", {}), key=lambda k: (-sources["model_weather_exhibition"][k], k))[:5]
    if name == "model_market_blend":
        return blend_sources(sources, 0.5, 0.5)[:5]
    if name in {"reverse_four_plus_model", "reverse_ranked_five",
                 "reverse_top1_plus_model", "reverse_top2_plus_model",
                 "reverse_top3_plus_model", "reverse_top4_plus_model"}:
        base = blend_sources(sources, 0.7, 0.3)
        reverse_rank = sorted(
            REVERSE_PAIRS,
            key=lambda key: (-sources.get("model_exhibition", {}).get(key, 0.0)
                             - sources.get("market", {}).get(key, 0.0), key),
        )
        count = {
            "reverse_top1_plus_model": 1,
            "reverse_top2_plus_model": 2,
            "reverse_top3_plus_model": 3,
            "reverse_top4_plus_model": 4,
            "reverse_four_plus_model": 4,
            "reverse_ranked_five": 4,
        }[name]
        selected = reverse_rank[:count]
        return selected + [key for key in base if key not in selected][:5-count]
    return []


def evaluate(tickets, outcome):
    row = blank()
    if len(tickets) != 5 or not outcome:
        return row
    row["settled"] = 1
    row["stake"] = STAKE
    if outcome["winning"] in tickets:
        row["hits"] = 1
        row["revenue"] = outcome["payout"]
    return row


def evaluate_pair(pair, outcome):
    row = blank()
    if not outcome:
        return row
    row["settled"] = 1
    row["stake"] = 100
    if outcome["winning"] == pair:
        row["hits"] = 1
        row["revenue"] = outcome["payout"]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-06")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/exacta_reverse_kimarite_v1.json")
    args = parser.parse_args()

    weights, _, _, _ = model.assets()
    methods = (
        "model_base",
        "model_exhibition",
        "model_weather_exhibition",
        "model_market_blend",
        "reverse_four_plus_model",
        "reverse_ranked_five",
        "reverse_top1_plus_model",
        "reverse_top2_plus_model",
        "reverse_top3_plus_model",
        "reverse_top4_plus_model",
    )
    daily = {}
    method_total = {name: blank() for name in methods}
    reverse_total = {key: blank() for key in REVERSE_PAIRS}
    kimarite = Counter()
    by_kimarite = defaultdict(Counter)
    by_kimarite_second = defaultdict(Counter)
    by_winner_course = defaultdict(Counter)
    by_venue = defaultdict(Counter)
    by_race_no = defaultdict(Counter)
    feature_coverage = Counter()
    latest_details = []
    history = defaultdict(list)
    prediction_cache = {}

    for day in date_range(dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)):
        market = hit.common.git_json(full.LIVE_REF, "live/%s/exacta_latest.json" % day) or {}
        day_total = {name: blank() for name in methods}
        history_snapshot = {key: tuple(values[-20:]) for key, values in history.items()}
        day_history_updates = []
        for race in market.get("races", []):
            key = str(race.get("key", ""))
            result = hit.common.git_json(full.LIVE_REF, "live/%s/results/%s.json" % (day, key)) or {}
            outcome = parse_result(result)
            if not outcome:
                continue
            entry = read_entry(day, key)
            exhibition = read_preview(day, key, race)
            boats = model.boat_data(entry)
            recovered = {}
            if not boats:
                if day not in prediction_cache:
                    prediction_cache[day] = hit.common.git_json(
                        full.LIVE_REF, "live/%s/predictions_latest.json" % day
                    ) or {}
                pred = next(
                    (row for row in prediction_cache[day].get("races", [])
                     if str(row.get("key", "")) == key),
                    None,
                )
                recovered = recovered_reference_sources(pred)
                if recovered:
                    feature_coverage["recovered_entry_reference"] += 1
                else:
                    feature_coverage["missing_entry"] += 1
                    continue
            for boat, values in boats.items():
                rider = values[0]
                finish = outcome["finish"].get(boat)
                course = outcome["actual_course"].get(boat)
                if finish is not None and course is not None:
                    day_history_updates.append(
                        ((int(key.split("-", 1)[0]), rider),
                         (boat, finish, course, outcome["start_time"].get(boat)))
                    )
            if exhibition is None:
                feature_coverage["missing_exhibition"] += 1
            else:
                feature_coverage["exhibition_available"] += 1
            sources = recovered or model_pair_sources(
                entry, exhibition, key.split("-", 1)[0], weights, history_snapshot
            )
            if not sources:
                feature_coverage["invalid_features"] += 1
                continue
            if sources.get("_feature_flags", {}).get("history_rows", 0):
                feature_coverage["history_rows_used"] += sources["_feature_flags"]["history_rows"]
            market_sources = full.source_rows(day, race, {
                key: {"research_exacta_x20": {}}
            })
            sources["market"] = market_sources.get("exacta_market", {})
            for name in methods:
                row = evaluate(tickets_for(name, sources), outcome)
                add(day_total[name], row)
                add(method_total[name], row)
            for pair in REVERSE_PAIRS:
                row = evaluate_pair(pair, outcome)
                add(reverse_total[pair], row)
            method = outcome["kimarite"]
            kimarite[method] += 1
            winner_frame, second_frame = outcome["winning"].split("-", 1)
            by_kimarite[method][winner_frame] += 1
            by_kimarite_second[method][second_frame] += 1
            course = outcome["actual_course"].get(int(outcome["winning"].split("-", 1)[0]))
            by_winner_course[str(course or "unknown")][method] += 1
            venue, race_no = key.split("-", 1)
            by_venue[venue][method] += 1
            by_race_no[race_no][method] += 1
            if day == args.end:
                latest_details.append({
                    "key": key,
                    "tickets": tickets_for("reverse_ranked_five", sources),
                    "winning": outcome["winning"],
                    "kimarite": method,
                    "hit": outcome["winning"] in tickets_for("reverse_ranked_five", sources),
                })
        for history_key, history_row in day_history_updates:
            history[history_key].append(history_row)
        if any(row["settled"] for row in day_total.values()):
            daily[day] = {name: rates(row) for name, row in day_total.items()}

    # Remove internal feature keys from JSON-compatible summaries.
    summary = {name: rates(row) for name, row in method_total.items()}
    reverse_summary = {pair: rates(row) for pair, row in reverse_total.items()}
    article_rates = {
        "逃げ": 52.5, "差し": 12.3, "まくり": 15.5,
        "まくり差し": 12.4, "抜き": 6.5, "恵まれ": 0.8,
    }
    total_kimarite = sum(kimarite.values())
    article_comparison = {
        key: {
            "observed_pct": round(100 * kimarite.get(key, 0) / total_kimarite, 2)
            if total_kimarite else None,
            "article_pct": value,
            "difference_pp": round(
                100 * kimarite.get(key, 0) / total_kimarite - value, 2
            ) if total_kimarite else None,
        }
        for key, value in article_rates.items()
    }
    report = {
        "policy": "exacta-reverse-kimarite-feature-research-v1",
        "research_only": True,
        "production_changed": False,
        "objective": "evaluate independent 1-boat reversal and exhibition-aware exacta candidates",
        "date_range": [args.start, args.end],
        "methods": summary,
        "reverse_pair_methods": reverse_summary,
        "daily": daily,
        "coverage": dict(feature_coverage),
        "latest_day_details": latest_details,
        "kimarite": {
            "overall": dict(kimarite),
            "by_kimarite_winner_frame": {
                key: dict(value) for key, value in by_kimarite.items()
            },
            "by_kimarite_second_frame": {
                key: dict(value) for key, value in by_kimarite_second.items()
            },
            "by_winner_actual_course": {
                key: dict(value) for key, value in by_winner_course.items()
            },
            "by_venue": {key: dict(value) for key, value in by_venue.items()},
            "by_race_no": {key: dict(value) for key, value in by_race_no.items()},
        },
        "article_comparison": article_comparison,
        "reference_articles": [
            "https://kyoutei-navi.com/beginner/boat-no2/",
            "https://boatbank.jp/column/kyotei-kimarite",
        ],
        "reference_use": "article statistics are hypotheses only; no article percentage is used as a fixed probability",
        "limitations": [
            "The current saved live exhibition format does not include a complete pre-race racer-history panel for every race.",
            "The v0.3 weights are used as an independent research baseline. They are not retrained by this script.",
            "Base-model evaluation also accepts valid pre-cutoff entry without exhibition; exhibition-specific models use exhibition rows only.",
            "Kimarite is an official post-race label used only for outcome stratification, never as a forecast input.",
        ],
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "days": len(daily),
        "methods": summary,
        "reverse_pairs": reverse_summary,
        "coverage": dict(feature_coverage),
        "kimarite": dict(kimarite),
        "article_comparison": article_comparison,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
