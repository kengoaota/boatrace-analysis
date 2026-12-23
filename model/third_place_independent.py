"""Independent exact-third-place model.

This model intentionally excludes odds, the five exacta methods, x20, and
the existing trifecta models.  It is a shadow-only output until walk-forward
evaluation demonstrates stable precision.
"""
from math import exp, sqrt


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


def predict(boats, venue, history, preview=None, weather=None):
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
    return {
        "status": "ready",
        "model": "exact-third-independent-v1",
        "shadow_only": True,
        "inputs": {
            "five_way_used": False,
            "x20_used": False,
            "market_odds_used": False,
            "trifecta_model_used": False,
        },
        "probabilities": {str(boat): round(probabilities[boat], 6) for boat in range(1, 7)},
        "ranked_boats": ranked,
        "candidate": top if qualified else None,
        "decision": "watch" if qualified else "skip",
        "reason": "exact-third threshold met" if qualified else "confidence, margin, or history threshold unmet",
        "evidence": {str(boat): evidence[boat] for boat in range(1, 7)},
    }
