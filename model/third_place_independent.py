"""Independent exact-third-place model.

This model remains independent of the five exacta methods, x20, and the
existing trifecta models.  When a complete pre-cutoff 3T quote book is
available, the displayed third-lane rank receives a capped market-value
correction.  Probability remains the main signal so the model does not chase
long shots solely because their odds are high.
"""
from math import exp, log, sqrt


def _clip(value, lower=0.0, upper=1.0):
    return max(lower, min(upper, value))


def _mean(values, default=0.0):
    return sum(values) / len(values) if values else default


def _third_rates(rows):
    rows = tuple(rows or ())
    n = len(rows)
    exact = _mean([finish == 3 for _, finish, _, _ in rows])
    middle = _mean([2 <= finish <= 4 for _, finish, _, _ in rows])
    return n, exact, middle


def _course_third_rate(rows, boat):
    course_rows = [finish for _, finish, course, _ in (rows or ()) if course == boat]
    return len(course_rows), _mean([finish == 3 for finish in course_rows])


def _stable_start(rows):
    values = [st for _, _, _, st in (rows or ()) if isinstance(st, (int, float)) and 0 <= st <= .6]
    if len(values) < 3:
        return .5
    avg = _mean(values)
    return _clip(1 - sqrt(_mean([(v - avg) ** 2 for v in values])) / .12)


def _middle_exhibition(preview):
    try:
        times = {int(x["boat"]): float(x["exhibition_time"]) for x in preview["boats"]}
        if set(times) != set(range(1, 7)):
            return {boat: .5 for boat in range(1, 7)}
        ordered = sorted(times, key=times.get)
        rank = {boat: i for i, boat in enumerate(ordered)}
        # A strictly fastest boat is not automatically ideal for 3rd.
        return {boat: 1 - abs(rank[boat] - 2.5) / 2.5 for boat in range(1, 7)}
    except (KeyError, TypeError, ValueError):
        return {boat: .5 for boat in range(1, 7)}


def _middle_strength(boats):
    motor = [boats[b][4] for b in range(1, 7)]
    hull = [boats[b][5] for b in range(1, 7)]
    m0, h0 = _mean(motor), _mean(hull)
    return {
        boat: 1 - _clip((abs(boats[boat][4] - m0) + abs(boats[boat][5] - h0)) / 30)
        for boat in range(1, 7)
    }


def _weather_middle_adjustment(weather, boat):
    if not weather:
        return .5
    try:
        speed, wave, _ = weather
        rough = _clip((float(speed or 0) + 1.5 * float(wave or 0)) / 12)
        # In rough conditions, center lanes are modestly preferred for 3rd.
        center = 1 - abs(boat - 3.5) / 2.5
        return .5 + .15 * rough * (center - .5)
    except (TypeError, ValueError):
        return .5


def predict(boats, venue, history, preview=None, weather=None, trifecta_odds=None):
    """Return an independent exact-third-place shadow prediction."""
    if set(boats) != set(range(1, 7)):
        return {"status": "unavailable", "reason": "six_boats_required"}

    exhibition = _middle_exhibition(preview)
    strength = _middle_strength(boats)
    raw, evidence = {}, {}
    for boat in range(1, 7):
        rider, grade, _, _, _, _ = boats[boat]
        rows = history.get((venue, rider), ())
        n, exact, middle = _third_rates(rows)
        course_n, course_exact = _course_third_rate(rows, boat)
        exact_smoothed = (exact * n + .167 * 12) / (n + 12)
        course_smoothed = (course_exact * course_n + .167 * 6) / (course_n + 6)
        grade_bonus = {"A1": .015, "A2": .008, "B1": 0.0, "B2": -.006}.get(grade, 0.0)
        raw[boat] = (
            2.20 * exact_smoothed
            + 1.35 * course_smoothed
            + .75 * middle
            + .60 * exhibition[boat]
            + .45 * strength[boat]
            + .35 * _stable_start(rows)
            + .30 * _weather_middle_adjustment(weather, boat)
            + grade_bonus
        )
        evidence[boat] = {"history_rows": n, "course_rows": course_n}

    scale = max(raw.values())
    unnormalised = {boat: exp((value - scale) * 2.2) for boat, value in raw.items()}
    total = sum(unnormalised.values())
    probabilities = {boat: unnormalised[boat] / total for boat in range(1, 7)}
    ranked = sorted(probabilities, key=probabilities.get, reverse=True)
    top, second = ranked[:2]
    enough_history = evidence[top]["history_rows"] >= 8
    qualified = probabilities[top] >= .25 and probabilities[top] - probabilities[second] >= .035 and enough_history

    # Balance precision with payout quality only when a complete pre-cutoff 3T
    # book exists.  The probability model remains dominant; this is a capped
    # value correction, never an odds-only long-shot selector.
    payout_proxy = {boat: None for boat in range(1, 7)}
    target_band_proxy = {boat: None for boat in range(1, 7)}
    target_band_share = {boat: None for boat in range(1, 7)}
    value_scores = dict(probabilities)
    odds_used = False
    target_band_used = False
    if isinstance(trifecta_odds, dict):
        buckets = {boat: [] for boat in range(1, 7)}
        for key, quote in trifecta_odds.items():
            try:
                parts = tuple(int(x) for x in str(key).split("-"))
                if len(parts) == 3 and len(set(parts)) == 3 and parts[-1] in buckets and 1 <= float(quote):
                    buckets[parts[-1]].append(float(quote))
            except (TypeError, ValueError):
                continue
        if all(len(values) >= 10 for values in buckets.values()):
            logs = {boat: sum(log(value) for value in values) / len(values)
                    for boat, values in buckets.items()}
            center = sum(logs.values()) / 6
            payout_proxy = {boat: exp(logs[boat] - center) for boat in buckets}
            # 20% value weight / 80% probability weight.
            value_scores = {
                boat: probabilities[boat] ** .80 * payout_proxy[boat] ** .20
                for boat in probabilities
            }
            odds_used = True
            # The observed failure is concentrated in the 10-99x payout band.
            # Use only quotes in that band for the value correction when every
            # third-place bucket has enough observations.  This keeps the
            # under-10x behavior probability-led instead of chasing long shots.
            band_buckets = {
                boat: [value for value in values if 10 <= value < 100]
                for boat, values in buckets.items()
            }
            if all(len(values) >= 4 for values in band_buckets.values()):
                band_logs = {
                    boat: sum(log(value) for value in values) / len(values)
                    for boat, values in band_buckets.items()
                }
                band_center = sum(band_logs.values()) / 6
                target_band_proxy = {
                    boat: exp(band_logs[boat] - band_center)
                    for boat in band_buckets
                }
                target_band_share = {
                    boat: len(band_buckets[boat]) / len(buckets[boat])
                    for boat in buckets
                }
                # Band fit is capped to a modest 20% weight; probability
                # remains dominant and the candidate safety gate still
                # requires the probability leader to be sufficiently close.
                value_scores = {
                    boat: probabilities[boat] ** .80
                    * target_band_proxy[boat] ** .20
                    for boat in probabilities
                }
                target_band_used = True
    balanced_ranked = sorted(value_scores, key=lambda boat: (-value_scores[boat], boat))
    balanced_top = balanced_ranked[0]
    # Do not move to a payout-favored boat unless its probability remains close
    # to the probability leader.  The displayed rank still uses all three
    # value-ranked candidates when the quote book is complete.
    selected = balanced_top if (
        odds_used and probabilities[balanced_top] >= probabilities[top] * .70
    ) else top
    selection_mode = "probability_only"
    display_ranked = ranked
    if odds_used:
        display_ranked = balanced_ranked
        selection_mode = "roi_target_band_balanced" if target_band_used else "roi_market_balanced"
    return {
        "status": "ready",
        "model": "exact-third-independent-v2-roi-balanced",
        "shadow_only": True,
        "inputs": {
            "five_way_used": False,
            "x20_used": False,
            "market_odds_used": odds_used,
            "target_payout_band": "10-99x",
            "target_band_odds_used": target_band_used,
            "trifecta_model_used": False,
            "roi_priority": odds_used,
            "roi_value_weight": .20,
        },
        "probabilities": {str(boat): round(probabilities[boat], 6) for boat in range(1, 7)},
        "payout_proxy": {str(boat): None if payout_proxy[boat] is None else round(payout_proxy[boat], 6)
                         for boat in range(1, 7)},
        "target_band_proxy": {str(boat): None if target_band_proxy[boat] is None
                              else round(target_band_proxy[boat], 6)
                              for boat in range(1, 7)},
        "target_band_share": {str(boat): None if target_band_share[boat] is None
                              else round(target_band_share[boat], 6)
                              for boat in range(1, 7)},
        "value_scores": {str(boat): round(value_scores[boat], 8) for boat in range(1, 7)},
        "ranked_boats": display_ranked,
        "probability_ranked_boats": ranked,
        "balanced_ranked_boats": balanced_ranked,
        "roi_ranked_boats": display_ranked,
        "selection_mode": selection_mode,
        "candidate": selected if qualified else None,
        "decision": "watch" if qualified else "skip",
        "reason": (
            "ROI-balanced exact-third threshold met" if qualified and odds_used
            else "exact-third threshold met" if qualified
            else "confidence, margin, or history threshold unmet"
        ),
        "evidence": {str(boat): evidence[boat] for boat in range(1, 7)},
    }

