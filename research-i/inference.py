"""Direct three-boat set inference using the frozen I model."""
from itertools import combinations

import numpy as np
from scipy.special import softmax

TRIOS = np.array(list(combinations(range(6), 3)))


def set_features(boats):
    selected = boats[:, TRIOS, :]
    return np.concatenate([selected.mean(axis=2), np.ptp(selected, axis=2)], axis=2).astype(np.float32)


def from_live_features(features):
    g = features["G_independent_positions"]
    if g.shape != (6, 115):
        raise ValueError("Unexpected shared live feature layout")
    return np.concatenate([g[:, :13], g[:, 21:-24]], axis=1)


def probabilities(features, weights):
    matrix = set_features(features)
    if matrix.shape[-1] != len(weights):
        raise ValueError("Unexpected I coefficient dimension")
    q = softmax(matrix @ weights, axis=-1)
    if not np.isfinite(q).all() or not np.allclose(q.sum(axis=-1), 1):
        raise ValueError("Invalid direct trio probabilities")
    return q
