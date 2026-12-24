"""Joint third-place/exacta recovery candidate selection.

The five primary exacta picks are preserved. This helper selects at most one
additional exacta candidate when the independent third-place top-two forecast
has enough confidence. It is a display/research candidate, not an automatic
replacement or purchase decision.
"""
from __future__ import annotations

import math
import re
from typing import Any

METHOD_PRIORITY = (
    "exacta_market_15m",
    "exacta_market",
    "trifecta_market_marginal_15m",
    "trifecta_market_marginal",
)
DEFAULT_THRESHOLD = 0.35


def _pair(value: Any) -> str | None:
    digits = re.findall(r"[1-6]", str(value or ""))
    if len(digits) < 2 or digits[0] == digits[1]:
        return None
    return f"{digits[0]}-{digits[1]}"


def _rows(method: Any) -> list[dict[str, Any]]:
    if not isinstance(method, dict):
        return []
    rows = method.get("research_ranked_all") or method.get("ranked") or []
    out: list[dict[str, Any]] = []
    for rank, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        pair = _pair(row.get("combination"))
        if not pair:
            continue
        try:
            probability = float(row.get("market_probability", row.get("probability", 0.0)) or 0.0)
        except (TypeError, ValueError):
            probability = 0.0
        if not math.isfinite(probability) or probability < 0:
            continue
        odds = row.get("odds")
        try:
            odds = float(odds) if odds is not None else 0.0
        except (TypeError, ValueError):
            odds = 0.0
        out.append({"combination": pair, "probability": probability, "odds": odds, "rank": rank})
    return out


def _third_confidence(third: dict[str, Any]) -> tuple[list[int], float]:
    ranked = [
        int(boat)
        for boat in (third.get("ranked_boats") or [])
        if str(boat).isdigit() and 1 <= int(boat) <= 6
    ][:2]
    probabilities = third.get("probabilities") or {}
    confidence = sum(
        float(probabilities.get(str(boat), probabilities.get(boat, 0.0)) or 0.0)
        for boat in ranked
    )
    return ranked, confidence


def select_additional_exacta(
    exacta_methods: dict[str, Any],
    third: dict[str, Any],
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any] | None:
    """Return one extra exacta candidate, without changing the primary five."""
    if not isinstance(exacta_methods, dict) or not isinstance(third, dict):
        return None

    third_boats, confidence = _third_confidence(third)
    if len(third_boats) < 2 or confidence < threshold:
        return None

    source_rows: dict[str, list[dict[str, Any]]] = {}
    for name in METHOD_PRIORITY:
        rows = _rows(exacta_methods.get(name))
        if rows:
            source_rows[name] = rows
    if not source_rows:
        return None

    base_rows = source_rows.get("exacta_market_15m") or source_rows.get("exacta_market")
    if not base_rows or len({_pair(row["combination"]) for row in base_rows[:5]}) < 5:
        return None
    base = [_pair(row["combination"]) for row in base_rows[:5]]
    base = [pair for pair in base if pair]
    if len(base) != 5:
        return None
    base_set = set(base)

    union_score: dict[str, float] = {}
    support: dict[str, int] = {}
    odds_by_pair: dict[str, float] = {}
    for rows in source_rows.values():
        peak = max((row["probability"] for row in rows), default=0.0)
        if peak <= 0:
            continue
        for row in rows:
            pair = row["combination"]
            union_score[pair] = union_score.get(pair, 0.0) + row["probability"] / peak
            support[pair] = support.get(pair, 0) + 1
            odds_by_pair[pair] = max(odds_by_pair.get(pair, 0.0), row["odds"])

    candidates = []
    for pair, score in union_score.items():
        if pair in base_set:
            continue
        residual = sum(
            float(third.get("probabilities", {}).get(str(boat), 0.0) or 0.0)
            for boat in map(int, pair.split("-"))
        )
        odds = min(max(odds_by_pair.get(pair, 0.0), 0.0), 100.0)
        value_bonus = 1.0 + 0.25 * math.log1p(odds)
        reverse_bonus = 1.75 if pair[0] != "1" else 1.0
        soft_score = (score / (1.0 + 2.0 * residual)) * value_bonus * reverse_bonus
        candidates.append((soft_score, score, support.get(pair, 0), pair))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    soft_score, union_score_value, source_support, pair = candidates[0]
    return {
        "status": "ready",
        "policy": "third-linked-exacta-additional-v1",
        "threshold": threshold,
        "third_confidence": round(confidence, 6),
        "third_boats": third_boats,
        "base_exacta": base,
        "candidate": pair,
        "odds": odds_by_pair.get(pair) or None,
        "source_support": source_support,
        "score": round(soft_score, 8),
        "note": "追加1点。五方式の主予想は置換しない。",
    }
