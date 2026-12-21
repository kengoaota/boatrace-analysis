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
import subprocess
import unicodedata
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exacta_80_target_research as target
import exacta_full30_selector as full
import exacta_hit_rate_optimizer as hit
from model import runtime as model

STAKE = 500
REVERSE_PAIRS = ("2-1", "3-1", "4-1", "5-1")
ORDERS = list(permutations(range(1, 7), 3))
JST = dt.timezone(dt.timedelta(hours=9))
KIMARITE = ("逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ")
EVALUATION_START = "2026-12-14"
LATE_PERIOD_START = "2026-12-18"
SWAP_METHODS = ("reference", "one_swap_model", "one_swap_kimarite")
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
        net_yen=row["revenue"] - row["stake"],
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
                    rank, boat = (
                        unicodedata.normalize("NFKC", str(cell)).strip()
                        for cell in row[:2]
                    )
                    if re.fullmatch("[1-6]", rank) and re.fullmatch("[1-6]", boat):
                        finish[int(boat)] = int(rank)
        elif header == "スタート情報":
            for index, row in enumerate(table[1:], start=1):
                if not row:
                    continue
                m = re.match(r"\s*([1-6])\s+([.FfLl0-9]+)", unicodedata.normalize("NFKC", str(row[0])))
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


def timestamp(value):
    try:
        ts = dt.datetime.fromisoformat(str(value))
        return ts if ts.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def before_cutoff(value, cutoff):
    observed = timestamp(value)
    return observed is not None and cutoff is not None and observed < cutoff


def read_archive(day, path):
    return hit.common.git_json(full.LIVE_REF, f"live/{day}/{path}") or {}


def read_preview(day, key, cutoff):
    if cutoff is None:
        return None
    hhmm = cutoff.strftime("%H%M")
    stored = read_archive(day, f"exhibition_live/{key}/{hhmm}.json")
    snap = stored.get("pages", {}).get("beforeinfo", {})
    if snap.get("status") == "saved" and before_cutoff(snap.get("fetched_at"), cutoff):
        return stored
    return None


def read_entry(day, key, cutoff):
    if cutoff is not None:
        for directory in ("morning_entries", "recovery_entries"):
            entry = read_archive(day, f"{directory}/{key}.json")
            if (
                entry.get("status") == "saved"
                and before_cutoff(entry.get("fetched_at"), cutoff)
                and set(model.boat_data(entry)) == set(range(1, 7))
            ):
                return entry, directory
    return {}, "no_verified_entry"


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
        "history_rows": sum(
            len(history.get((int(venue), values[0]), ()))
            for values in boats.values()
        ),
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


class KimariteHistory:
    """Estimate the winning method and conditional second-place probabilities."""

    def __init__(self):
        self.course_methods = defaultdict(Counter)
        self.venue_course_methods = defaultdict(Counter)
        self.second_frames = defaultdict(Counter)
        self.venue_second_frames = defaultdict(Counter)

    def update(self, venue, outcome):
        first, second = map(int, outcome["winning"].split("-"))
        course = outcome["actual_course"].get(first)
        method = outcome["kimarite"]
        if method not in KIMARITE:
            return
        if course is not None:
            self.course_methods[course][method] += 1
            self.venue_course_methods[venue, course][method] += 1
        self.second_frames[first, method][second] += 1
        self.venue_second_frames[venue, first, method][second] += 1

    def pair_probabilities(self, venue, base_pairs, preview):
        courses = {
            row["boat"]: row.get("exhibition_course")
            for row in (preview or {}).get("boats", [])
        }
        if set(courses.values()) != set(range(1, 7)):
            courses = {frame: frame for frame in range(1, 7)}
        estimate = {}
        for first in range(1, 7):
            pairs = {second: f"{first}-{second}" for second in range(1, 7) if second != first}
            first_prob = sum(base_pairs.get(pair, 0.0) for pair in pairs.values())
            if first_prob <= 0:
                continue
            course = courses[first]
            national_methods = self.course_methods[course]
            venue_methods = self.venue_course_methods[venue, course]
            national_total = sum(national_methods.values())
            venue_total = sum(venue_methods.values())
            for second, pair in pairs.items():
                base_second_prob = base_pairs.get(pair, 0.0) / first_prob
                second_prob = 0.0
                for method in KIMARITE:
                    national_method = (national_methods[method] + 1) / (national_total + 6)
                    method_prob = (venue_methods[method] + 30 * national_method) / (venue_total + 30)
                    national = self.second_frames[first, method]
                    local = self.venue_second_frames[venue, first, method]
                    pooled = (national[second] + 50 * base_second_prob) / (sum(national.values()) + 50)
                    conditional = (local[second] + 30 * pooled) / (sum(local.values()) + 30)
                    second_prob += method_prob * conditional
                estimate[pair] = first_prob * second_prob
        return estimate


def one_swap(reference, pair_probs, market, threshold=1.0, weakest=False):
    if len(reference) != 5 or not pair_probs:
        return reference
    market = normalized(market)
    scores = {
        pair: 0.65 * pair_probs.get(pair, 0.0) + 0.35 * market.get(pair, 0.0)
        if market else pair_probs.get(pair, 0.0)
        for pair in PAIR_KEYS
    }
    candidates = [pair for pair in REVERSE_PAIRS if pair not in reference]
    if not candidates:
        return reference
    best = max(candidates, key=scores.get)
    if weakest:
        replaced = min(reference, key=scores.get)
        if scores[best] > threshold * scores[replaced]:
            return [pair for pair in reference if pair != replaced] + [best]
    elif scores[best] > threshold * scores[reference[-1]]:
        return reference[:4] + [best]
    return reference


def market_sources_for(day, race, cutoff, x20_by_key):
    if cutoff is None or race.get("retrospective"):
        return {}
    # Use frozen ranked records with observed, pre-deadline calculations.
    # No retrospective reconstruction from later odds snapshots.
    methods = {
        name: method for name, method in race.get("methods", {}).items()
        if not method.get("retrospective")
        and before_cutoff(method.get("calculated_at") or race.get("calculated_at"), cutoff)
        and all(
            before_cutoff(method[field], cutoff)
            for field in ("source_odds_at", "source_publisher_at", "exacta_odds_at")
            if method.get(field)
        )
    }
    independent = x20_by_key.get(race.get("key"), {}).get("research_exacta_x20", {})
    frozen_x20 = {}
    if (isinstance(independent, dict) and not independent.get("retrospective")
            and before_cutoff(independent.get("calculated_at"), cutoff)):
        frozen_x20 = hit.normalized_candidates(independent, "model_probability")
    sources = {
        name: hit.normalized_candidates(method, "market_probability")
        for name, method in methods.items() if name in full.SOURCES
    }
    sources["exacta_x20"] = frozen_x20
    return sources


def paired_rates(row, confirmed):
    return dict(
        rates(row),
        prediction_pct=round(100 * row["settled"] / confirmed, 2) if confirmed else None,
        all_confirmed_hit_pct=round(100 * row["hits"] / confirmed, 2) if confirmed else None,
    )


def rival_conditions(entry, preview, frame):
    boats = model.boat_data(entry)
    if set(boats) != set(range(1, 7)):
        return None
    points = (preview or {}).get("pages", {}).get("beforeinfo", {}).get("preview", {}).get("boats", [])
    times = {row.get("boat"): row.get("exhibition_time") for row in points}
    one, other = boats[1], boats[frame]
    if times.get(1) is None or times.get(frame) is None:
        return None
    try:
        t1, tx = float(times[1]), float(times[frame])
    except (TypeError, ValueError):
        return None
    return (frame, int(other[2] > one[2]), int(other[4] > one[4]), int(tx < t1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-12-06")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--out", default="research/exacta_reverse_kimarite_v1.json")
    args = parser.parse_args()
    weights, _, _, _ = model.assets()

    method_names = (
        "model_base", "model_exhibition", "model_weather_exhibition", "model_market_blend",
        "reverse_top1_plus_model", "reverse_top2_plus_model",
        "reverse_top3_plus_model", "reverse_top4_plus_model",
    )
    method_total = {name: blank() for name in method_names}
    reverse_total = {name: blank() for name in REVERSE_PAIRS}
    feature_coverage = Counter()
    evaluation_days = {}
    latest_details = []
    live_results = KimariteHistory()
    venue_stats = defaultdict(Counter)
    global_stats = Counter()
    rider_history = defaultdict(list)
    by_kimarite = Counter()
    by_kimarite_second = defaultdict(Counter)
    by_winner_course = defaultdict(Counter)
    paired_summary = defaultdict(lambda: {name: blank() for name in SWAP_METHODS})
    paired_changes = defaultdict(lambda: {name: Counter() for name in SWAP_METHODS[1:]})
    sweep = defaultdict(lambda: {"threshold": None, "weakest": False, "total": blank(), "lost": 0, "gained": 0, "changed": 0, "no_one_win": blank(), "one_win": blank()})
    confirmed = Counter()
    missing_by_status = Counter()
    rival_stats = defaultdict(Counter)
    rival_pairs = Counter()
    rival_trials = Counter()
    additional_stats = defaultdict(lambda: {"settled": 0, "hits": 0, "stake": 0, "revenue": 0, "additional_races": 0, "additional_hits": 0, "additional_revenue": 0})
    swap_history = defaultdict(Counter)
    swap_diagnostics = defaultdict(Counter)
    gate_summary = defaultdict(blank)
    gate_choices = Counter()
    segment_history = defaultdict(lambda: defaultdict(blank))
    segment_results = defaultdict(lambda: defaultdict(blank))
    segment_choices = Counter()
    ensemble = defaultdict(lambda: defaultdict(blank))
    ensemble_history = defaultdict(blank)
    ensemble_choice = Counter()
    diagnostic = defaultdict(Counter)
    forward = defaultdict(lambda: defaultdict(blank))
    forward_changes = defaultdict(Counter)
    attribution_daily = defaultdict(lambda: {
        "market": blank(), "entry": blank(), "exhibition": blank(),
        "agreement": Counter(), "winner_factors": defaultdict(Counter), "market_ranks": Counter()
    })

    for day in date_range(dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)):
        in_evaluation = day >= EVALUATION_START
        market_book = read_archive(day, "exacta_latest.json")
        market_by_key = {row["key"]: row for row in market_book.get("races", []) if row.get("key")}
        schedule = read_archive(day, "schedule.json").get("races", {})
        x20_book = hit.common.git_json(full.INDEPENDENT_REF, f"{day}/x20_latest.json") or {}
        x20_by_key = {row["key"]: row for row in x20_book.get("races", []) if row.get("key")}
        day_coverage = Counter()
        results_to_add = []
        day_details = []
        ensemble_day = defaultdict(blank)
        swap_day = defaultdict(Counter)
        segment_day = defaultdict(lambda: defaultdict(blank))
        midnight_next = dt.datetime.combine(
            dt.date.fromisoformat(day) + dt.timedelta(days=1), dt.time.min, JST
        )
        if in_evaluation:
            day_coverage["scheduled"] = len(schedule)

        for key in sorted(schedule.keys() | market_by_key.keys()):
            race = market_by_key.get(key, {})
            clock = schedule.get(key, {}).get("deadline_jst")
            cutoff = timestamp(race.get("cutoff"))
            if cutoff is None and clock:
                cutoff = timestamp(f"{day}T{clock}+09:00")
            venue = key.split("-", 1)[0]
            result = read_archive(day, f"results/{key}.json")
            outcome = parse_result(result)
            if not outcome:
                if in_evaluation:
                    missing_by_status[str(result.get("status", "missing_result"))] += 1
                continue

            entry, entry_kind = read_entry(day, key, cutoff)
            if before_cutoff(result.get("fetched_at"), midnight_next):
                results_to_add.append((cutoff or midnight_next, key, entry, outcome))
            elif in_evaluation:
                day_coverage["late_or_untimed_history_result"] += 1
            if not in_evaluation:
                continue

            day_coverage["confirmed"] += 1
            day_coverage[entry_kind] += 1
            preview = read_preview(day, key, cutoff)
            day_coverage["verified_exhibition" if preview else "no_verified_exhibition"] += 1
            sources = model_pair_sources(entry, preview, venue, weights, rider_history) if entry else {}
            flags = sources.get("_feature_flags", {})
            if flags.get("history_rows"):
                day_coverage["races_using_prior_rider_history"] += 1
                day_coverage["prior_rider_observations_used"] += flags["history_rows"]
            frozen = market_sources_for(day, race, cutoff, x20_by_key)
            market = frozen.get("exacta_market") or frozen.get("trifecta_market_marginal") or {}
            sources["market"] = market
            base_pairs = (
                sources.get("model_weather_exhibition")
                or sources.get("model_exhibition")
                or sources.get("model_base")
                or {}
            )
            reference = target.tickets_for(frozen, venue, venue_stats, global_stats, 0.05)
            if len(reference) == 5:
                reference_kind = "frozen_market_reference"
            elif base_pairs:
                reference = target.ordered(base_pairs)[:5]
                reference_kind = "pre_race_model_reference"
            elif sum(global_stats.values()) >= 30:
                reference = sorted(
                    PAIR_KEYS, key=lambda pair: (-target.prior_pair_prob(venue, pair, venue_stats, global_stats), pair)
                )[:5]
                reference_kind = "prior_results_reference"
            else:
                reference = []
                reference_kind = "no_reference"
            day_coverage[reference_kind] += 1
            if sources.get("model_base"):
                for name in method_names:
                    add(method_total[name], evaluate(tickets_for(name, sources), outcome))
            for pair in REVERSE_PAIRS:
                add(reverse_total[pair], evaluate_pair(pair, outcome))

            exacta = frozen.get("exacta_market", {})
            entry_probs = sources.get("model_base", {})
            exhibition_probs = sources.get("model_exhibition", {})
            if len(exacta) >= 5 and len(entry_probs) == 30 and len(exhibition_probs) == 30:
                attribution = attribution_daily[day]
                selections = {
                    "market": sorted(exacta, key=lambda pair: (-exacta[pair], pair))[:5],
                    "entry": sorted(entry_probs, key=lambda pair: (-entry_probs[pair], pair))[:5],
                    "exhibition": sorted(exhibition_probs, key=lambda pair: (-exhibition_probs[pair], pair))[:5],
                }
                for name, selection in selections.items():
                    add(attribution[name], evaluate(selection, outcome))
                status = tuple(int(outcome["winning"] in selections[name]) for name in ("market", "entry", "exhibition"))
                attribution["agreement"]["market_%d_entry_%d_exhibition_%d" % status] += 1
                ranked = sorted(exacta, key=lambda pair: (-exacta[pair], pair))
                rank = "rank_%d" % (ranked.index(outcome["winning"]) + 1) if outcome["winning"] in ranked else "outside_saved_ranking"
                attribution["market_ranks"][rank] += 1
                first = int(outcome["winning"].split("-")[0])
                group = "one_won" if first == 1 else "one_lost"
                factor = attribution["winner_factors"][group]
                factor["races"] += 1
                factor["kimarite:" + outcome["kimarite"]] += 1
                boats = model.boat_data(entry)
                if first != 1 and first in boats and 1 in boats:
                    one, rival = boats[1], boats[first]
                    factor["national_rate_rival_higher"] += int(rival[2] > one[2])
                    factor["motor_rate_rival_higher"] += int(rival[4] > one[4])
                    factor["winner_grade:" + rival[1]] += 1
                    exhibition_rows = sources.get("_preview", {}).get("boats", [])
                    times = {row.get("boat"): row.get("exhibition_time") for row in exhibition_rows}
                    if first in times and 1 in times and times[first] is not None and times[1] is not None:
                        factor["exhibition_rival_faster"] += int(times[first] < times[1])

            # Every rival contributes an observation, whether it wins or loses.
            conditions = {frame: rival_conditions(entry, preview, frame) for frame in range(2, 6)}
            actual = outcome["winning"]
            actual_first = int(actual.split("-")[0])
            for frame, features in conditions.items():
                if features is None:
                    continue
                _, stronger, motor, faster = features
                rank = "unknown"
                if exacta:
                    order = sorted(exacta, key=lambda pair: (-exacta[pair], pair))
                    pair = f"{frame}-1"
                    rank = "top5" if pair in order[:5] else ("outside_top5" if len(order) >= 5 else "unknown")
                labels = [
                    f"frame:{frame}", f"national_higher:{stronger}",
                    f"motor_higher:{motor}", f"exhibition_faster:{faster}",
                    f"national:{stronger}_motor:{motor}_exhibition:{faster}",
                    f"market_pair:{rank}",
                ]
                for label in labels:
                    diagnostic[label]["rival_opportunities"] += 1
                    diagnostic[label]["rival_wins"] += int(actual_first == frame)
                    diagnostic[label]["rival_first_one_second"] += int(actual == f"{frame}-1")

            for multiplier in (1.0, 1.25, 1.5):
                name = f"conditional_prior_{multiplier:g}"
                selection = list(reference)
                probabilities = {}
                for frame, features in conditions.items():
                    if features is None or not rival_trials[frame]:
                        continue
                    prior = (rival_pairs[frame] + 1) / (rival_trials[frame] + 30)
                    stats = rival_stats[features]
                    probabilities[f"{frame}-1"] = (stats["pair_hits"] + 40 * prior) / (stats["n"] + 40)
                if len(selection) == 5 and probabilities and base_pairs:
                    candidates = [pair for pair in probabilities if pair not in selection]
                    if candidates:
                        best = max(candidates, key=lambda pair: (probabilities[pair], pair))
                        if probabilities[best] > multiplier * base_pairs.get(selection[-1], 0.0):
                            selection = selection[:4] + [best]
                row = evaluate(selection, outcome)
                for group in ("all", day, reference_kind):
                    add(forward[group][name], row)
                    base_hit = int(actual in reference)
                    forward_changes[group][name + "_changed"] += int(selection != reference)
                    forward_changes[group][name + "_gained"] += int(row["hits"] > base_hit)
                    forward_changes[group][name + "_lost"] += int(row["hits"] < base_hit)
            for group in ("all", day, reference_kind):
                add(forward[group]["reference"], evaluate(reference, outcome))

            source_probs = [normalized(v) for v in frozen.values() if len(v) >= 5]
            candidate_sets = {}
            for model_weight in (0.15, 0.35, 0.65):
                scores = {p: (model_weight * base_pairs.get(p, 0.0)
                              + (1 - model_weight) * sum(v.get(p, 0.0) for v in source_probs) / len(source_probs))
                          for p in PAIR_KEYS} if source_probs and base_pairs else {}
                candidate_sets["blend_" + str(model_weight)] = (
                    sorted(scores, key=lambda p: (-scores[p], p))[:5] if scores else reference)
            candidate_sets["reference"] = reference
            # Build race-state candidates only from pre-deadline entry and exhibition.
            challenged = [f for f, x in conditions.items() if x and sum(x[1:]) >= 2]
            segment = "challenged" if challenged else ("normal" if any(conditions.values()) else "missing")
            reverse_pool = [f"{f}-1" for f in challenged if f"{f}-1" not in reference]
            replacement = max(reverse_pool, key=lambda p: base_pairs.get(p, 0.0)) if reverse_pool and base_pairs else None
            candidate_sets["conditional_reverse"] = reference[:4] + [replacement] if replacement and len(reference) == 5 else reference
            hist = segment_history[segment]
            candidates = [n for n in ("reference", "blend_0.15", "blend_0.35", "blend_0.65", "conditional_reverse")
                          if hist[n]["settled"] >= 40]
            segment_method = max(candidates, key=lambda n: (hist[n]["hits"] / hist[n]["settled"], n)) if candidates else "reference"
            candidate_sets["segment_adaptive"] = candidate_sets[segment_method]
            proposed = candidate_sets["conditional_reverse"]
            changed = proposed != reference
            for g in ("all", day, "venue:" + venue):
                stat = additional_stats[g]
                stat["settled"] += 1
                stat["stake"] += 500 + (100 if changed else 0)
                stat["additional_races"] += int(changed)
                hit_any = outcome["winning"] in reference or (changed and outcome["winning"] == replacement)
                if hit_any:
                    stat["hits"] += 1
                    stat["revenue"] += outcome["payout"]
                if changed and outcome["winning"] == replacement:
                    stat["additional_hits"] += 1
                    stat["additional_revenue"] += outcome["payout"]
            gain = int(changed and outcome["winning"] in proposed and outcome["winning"] not in reference)
            loss = int(changed and outcome["winning"] in reference and outcome["winning"] not in proposed)
            # Explanatory labels are descriptive; only pre-race labels are used for the gate.
            winner, second = map(int, outcome["winning"].split("-"))
            selected_rival = int(replacement.split("-")[0]) if replacement else None
            feat = conditions.get(selected_rival) if selected_rival else None
            group = "signals_" + str(sum(feat[1:])) if feat else "no_candidate"
            labels = ["all", "venue:" + venue, group, "candidate:" + str(selected_rival),
                      "actual_winner:" + str(winner), "actual_second:" + str(second),
                      "kimarite:" + outcome["kimarite"], "market:" + reference_kind,
                      "entry:" + entry_kind]
            if feat:
                labels += ["national:" + str(feat[1]), "motor:" + str(feat[2]), "exhibition:" + str(feat[3])]
            for label in labels:
                row = swap_diagnostics[label]
                row["races"] += 1
                row["changed"] += int(changed)
                row["gained"] += gain
                row["lost"] += loss
                row["reference_hits"] += int(outcome["winning"] in reference)
            if changed:
                swap_day[group]["changed"] += 1
                swap_day[group]["gained"] += gain
                swap_day[group]["lost"] += loss
            hist_gate = swap_history[group]
            use_swap = changed and hist_gate["changed"] >= 30 and hist_gate["gained"] > hist_gate["lost"]
            candidate_sets["history_gate"] = proposed if use_swap else reference
            gate_choices["swapped" if use_swap else "reference"] += 1
            add(gate_summary["all"], evaluate(candidate_sets["history_gate"], outcome))
            add(gate_summary[day], evaluate(candidate_sets["history_gate"], outcome))
            segment_choices[segment + ":" + segment_method] += 1
            for name in ("reference", "blend_0.15", "blend_0.35", "blend_0.65", "conditional_reverse", "segment_adaptive"):
                add(segment_day[segment][name], evaluate(candidate_sets[name], outcome))
                add(segment_results[segment][name], evaluate(candidate_sets[name], outcome))

            eligible = [n for n, v in ensemble_history.items() if v["settled"] >= 100]
            chosen = max(eligible, key=lambda n: (ensemble_history[n]["hits"] / ensemble_history[n]["settled"], n)) if eligible else "reference"
            candidate_sets["adaptive"] = candidate_sets[chosen]
            ensemble_choice[chosen] += 1
            common = all(len(frozen.get(n, {})) >= 5 for n in full.SOURCES)
            for name, selection in candidate_sets.items():
                row = evaluate(selection, outcome)
                add(ensemble["all"][name], row)
                add(ensemble[day][name], row)
                add(ensemble_day[name], row)
                if common:
                    add(ensemble["common_five"][name], row)
            if common:
                for name in full.SOURCES:
                    selection = sorted(frozen[name], key=lambda p: (-frozen[name][p], p))[:5]
                    add(ensemble["common_five"][name], evaluate(selection, outcome))

            predicted_pairs = live_results.pair_probabilities(venue, base_pairs, sources.get("_preview"))
            tickets = {
                "reference": reference,
                "one_swap_model": one_swap(reference, base_pairs, market, 1.10, False),
                "one_swap_kimarite": one_swap(reference, predicted_pairs, market, 1.10, False),
            }
            for threshold in (0.8, 1.0, 1.1, 1.25, 1.5):
                for weakest in (False, True):
                    for source_name, probabilities in (("model", base_pairs), ("kimarite", predicted_pairs)):
                        name = f"{source_name}_t{threshold:g}_{'weakest' if weakest else 'last'}"
                        candidate = one_swap(reference, probabilities, market, threshold, weakest)
                        tickets[name] = candidate
                        cell = sweep[name]
                        cell["threshold"] = threshold
                        cell["weakest"] = weakest
                        score = evaluate(candidate, outcome)
                        add(cell["total"], score)
                        cell["changed"] += int(candidate != reference)
                        cell["gained"] += int(score["hits"] > int(outcome["winning"] in reference))
                        cell["lost"] += int(score["hits"] < int(outcome["winning"] in reference))
                        p1 = sum(value for pair, value in base_pairs.items() if pair.startswith("1-"))
                        segment = "one_win" if p1 >= 0.5 else "no_one_win"
                        add(cell[segment], score)
            groups = ["all", day, reference_kind]
            if day >= LATE_PERIOD_START:
                groups.append("2026-12-18_onward")
            rows = {
                name: evaluate(tickets[name], outcome)
                for name in SWAP_METHODS
            }
            for group in groups:
                confirmed[group] += 1
                for name, row in rows.items():
                    add(paired_summary[group][name], row)
                for name in SWAP_METHODS[1:]:
                    changes = paired_changes[group][name]
                    changes["changed"] += int(tickets[name] != reference)
                    changes["gained"] += int(rows[name]["hits"] > rows["reference"]["hits"])
                    changes["lost"] += int(rows[name]["hits"] < rows["reference"]["hits"])

            method = outcome["kimarite"]
            by_kimarite[method] += 1
            first, second = map(int, outcome["winning"].split("-"))
            by_kimarite_second[method][second] += 1
            by_winner_course[str(outcome["actual_course"].get(first, "unknown"))][method] += 1
            day_details.append({
                "key": key, "entry_source": entry_kind, "reference_source": reference_kind,
                "winning": outcome["winning"], "tickets": tickets,
            })

        for group, row in swap_day.items():
            swap_history[group].update(row)
        for segment, methods in segment_day.items():
            for name, row in methods.items():
                if name != "segment_adaptive":
                    add(segment_history[segment][name], row)
        for name, row in ensemble_day.items():
            if name != "adaptive":
                add(ensemble_history[name], row)
        # Finish the day's predictions before exposing any of its settled races.
        for _, key, entry, outcome in sorted(results_to_add, key=lambda row: (row[0], row[1])):
            venue = key.split("-", 1)[0]
            live_results.update(venue, outcome)
            prior_preview = read_preview(day, key, _)
            for frame in range(2, 6):
                features = rival_conditions(entry, prior_preview, frame)
                if features is None:
                    continue
                hit_pair = int(outcome["winning"] == f"{frame}-1")
                rival_stats[features]["n"] += 1
                rival_stats[features]["pair_hits"] += hit_pair
                rival_trials[frame] += 1
                rival_pairs[frame] += hit_pair
            target.update_stats(venue_stats, global_stats, venue, outcome["winning"])
            for boat, values in model.boat_data(entry).items():
                finish = outcome["finish"].get(boat)
                course = outcome["actual_course"].get(boat)
                if finish is not None and course is not None:
                    history_key = int(venue), values[0]
                    rider_history[history_key].append((boat, finish, course, outcome["start_time"].get(boat)))
                    rider_history[history_key] = rider_history[history_key][-20:]
        if in_evaluation and day_coverage:
            feature_coverage.update(day_coverage)
            evaluation_days[day] = dict(day_coverage)
            if day_details:
                latest_details = sorted(day_details, key=lambda row: row["key"])

    sweep_summary = {
        name: {
            "threshold": row["threshold"],
            "replace": "weakest" if row["weakest"] else "last_ticket",
            "overall": paired_rates(row["total"], confirmed["all"]),
            "gained": row["gained"], "lost": row["lost"], "changed": row["changed"],
            "one_win_probability_ge_50": paired_rates(row["one_win"], confirmed["all"]),
            "one_win_probability_lt_50": paired_rates(row["no_one_win"], confirmed["all"]),
        }
        for name, row in sweep.items()
    }
    paired = {
        group: {
            "confirmed": confirmed[group],
            "methods": {name: paired_rates(row, confirmed[group]) for name, row in rows.items()},
            "changes": {name: dict(row) for name, row in paired_changes[group].items()},
        }
        for group, rows in paired_summary.items()
    }
    attribution = {}
    overall = {"market": blank(), "entry": blank(), "exhibition": blank()}
    overall_agreement, overall_rank = Counter(), Counter()
    overall_factors = defaultdict(Counter)
    for day, values in sorted(attribution_daily.items()):
        for name in overall:
            add(overall[name], values[name])
        overall_agreement.update(values["agreement"])
        overall_rank.update(values["market_ranks"])
        for group, factors in values["winner_factors"].items():
            overall_factors[group].update(factors)
        attribution[day] = {
            "methods": {name: rates(values[name]) for name in overall},
            "agreement": dict(values["agreement"]),
        }
    report = {
        "additional_ticket_research": {
            "groups": {name: rates(row) for name, row in additional_stats.items()},
            "scope": "five-ticket reference plus at most one pre-deadline eligible reverse ticket; 100 yen per ticket; observational retrospective simulation; no ticket refund adjustment"
        },
        "swap_error_analysis": {
            "diagnostics": {name: dict(row) for name, row in swap_diagnostics.items()},
            "prior_day_history_gate": {name: rates(row) for name, row in gate_summary.items()},
            "gate_choices": dict(gate_choices),
            "notes": [
                "Winner, second and kimarite are retrospective diagnostics only and are never gate inputs.",
                "Signals use pre-cutoff inputs; gate requires 30 prior-day changed races and more gains than losses in its signal-count group.",
                "Descriptive associations do not establish causation; feature and model training date require audit."
            ],
        },
        "conditional_selection_research": {
            "segments": {segment: {name: rates(row) for name, row in methods.items()}
                         for segment, methods in segment_results.items()},
            "choices": dict(segment_choices),
            "definition": "challenged when any 2-5 rival beats boat 1 on at least two of national win rate, motor rate and exhibition time; missing otherwise handled separately",
            "note": "Comparisons are associations, not proven race developments; candidate and threshold selection are exploratory."
        },
        "ensemble_research": {
            "groups": {group: {name: rates(row) for name, row in rows.items()}
                       for group, rows in ensemble.items()},
            "adaptive_choices": dict(ensemble_choice),
            "limitations": [
                "Frozen market rankings may be incomplete and omitted values are not actual zero probabilities.",
                "Fixed blends are exploratory; pretrained model training period requires audit.",
                "Adaptive choices use earlier complete days only."
            ],
        },
        "policy": "exacta-reverse-kimarite-feature-research-v6",
        "research_only": True,
        "date_range": [EVALUATION_START, args.end],
        "history_warmup_start": args.start,
        "input_revisions": {
            ref: subprocess.check_output(["git", "rev-parse", ref], text=True).strip()
            for ref in ("HEAD", full.LIVE_REF, full.INDEPENDENT_REF)
        },
        "methods": {name: rates(row) for name, row in method_total.items()},
        "reverse_pair_methods": {pair: rates(row) for pair, row in reverse_total.items()},
        "coverage": dict(feature_coverage),
        "coverage_by_day": evaluation_days,
        "schedule_without_payable_exacta": dict(missing_by_status),
        "rival_opportunity_diagnostics": {
            key: dict(value, win_pct=round(100 * value["rival_wins"] / value["rival_opportunities"], 2),
                      exacta_pct=round(100 * value["rival_first_one_second"] / value["rival_opportunities"], 2))
            for key, value in sorted(diagnostic.items())
        },
        "forward_rival_condition_comparison": {
            group: {
                "methods": {name: rates(row) for name, row in rows.items()},
                "changes": dict(forward_changes[group]),
            }
            for group, rows in forward.items()
        },
        "market_vs_features": {
            "same_race_methods": {name: rates(row) for name, row in overall.items()},
            "by_day": attribution,
            "agreement": dict(overall_agreement),
            "winner_rank_in_saved_market": dict(overall_rank),
            "descriptive_winner_factors": {key: dict(value) for key, value in overall_factors.items()},
            "caveats": [
                "Same-race comparisons require pre-cutoff exacta rankings, entry and exhibition; missing cases remain in overall coverage.",
                "Outside saved ranking is not an exact popularity rank.",
                "Associations do not establish causal race mechanisms.",
                "Model v0.3 training period and historical tuning require audit before claiming out-of-sample results.",
                "Single exacta payout used; no per-ticket refund simulation.",
            ],
        },
        "paired_five_ticket_comparison": paired,
        "swap_threshold_sweep": sweep_summary,
        "latest_day_details": latest_details,
        "kimarite": {
            "overall": dict(by_kimarite),
            "by_kimarite_second_frame": {key: dict(value) for key, value in by_kimarite_second.items()},
            "by_winner_actual_course": {key: dict(value) for key, value in by_winner_course.items()},
        },
        "limitations": [
            "One week of retrospective research with fixed experimental parameters. Not independent confirmation for production.",
            "A prior-date history result is used only when its recorded observation preceded the end of its race day.",
            "The market reference uses frozen rankings. When unavailable, the pre-race entry model or past venue frequencies supply the reference.",
            "Published weather direction and actual race course are not inferred from outcomes. The model uses exhibition course or frame as a proxy.",
            "Single published exacta payout is used; no ticket-by-ticket refund simulation.",
        ],
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"coverage": dict(feature_coverage), "comparison": paired.get("all", {})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
