"""Third-place-only shadow model."""

from __future__ import annotations

import numpy as np


def third_marginals(ordered_probabilities, orders):
    """Return P(boat is exactly third) for boats 1..6."""
    q = np.asarray(ordered_probabilities, dtype=float)
    if q.ndim != 1 or len(q) != len(orders) or not np.isfinite(q).all():
        raise ValueError("invalid ordered probability vector")
    out = np.zeros(6, dtype=float)
    for probability, order in zip(q, orders):
        out[int(order[2]) - 1] += float(probability)
    total = out.sum()
    return out / total if total > 0 else out


def select(third_probabilities, minimum=0.22, margin=0.03, maximum=2):
    """Select candidates or abstain; thresholds remain shadow-only defaults."""
    p = np.asarray(third_probabilities, dtype=float)
    if p.shape != (6,) or not np.isfinite(p).all():
        return {"status": "skip", "reason": "invalid_probability"}
    order = np.argsort(-p, kind="stable")
    if p[order[0]] < minimum:
        return {"status": "skip", "reason": "below_probability_gate"}
    if p[order[0]] - p[order[1]] < margin:
        return {"status": "skip", "reason": "below_margin_gate"}
    return {
        "status": "shadow_predict",
        "candidates": [{"boat": int(i + 1), "third_probability": float(p[i])} for i in order[:maximum]],
        "gate": {"minimum": minimum, "margin": margin, "maximum": maximum},
    }
