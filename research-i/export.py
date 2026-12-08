"""Export only I and require parity with every frozen I probability."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import sqlite3
import sys
from datetime import date

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from inference import TRIOS, from_live_features, probabilities, set_features


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def run(args):
    source = args.research / "analysis/independent_markets_audit.py"
    text = source.read_text()
    anchor = "train=dd<="
    if text.count(anchor) != 1:
        raise ValueError("Unrecognized pinned I feature source")
    original = sys.argv, sys.path[:]
    sys.path.insert(0, str(source.parent.resolve()))
    sys.argv = [str(source), *map(lambda p: str(p.resolve()), (args.database, args.exhibition, args.code, args.weights))]
    scope = {"__name__": "__main__"}
    try:
        exec(compile(text.split(anchor)[0], str(source), "exec"), scope)
    finally:
        sys.argv, sys.path[:] = original
    x, dates, truth, keys = (scope[name] for name in ("x", "dd", "y", "keys"))
    series = []
    for name in ("past", "hist", "short"):
        a = scope[name]
        series.append(np.concatenate([a, a - a.mean(axis=1, keepdims=True)], axis=2))
    boats = np.concatenate([x[:, :, :13], scope["shape"], *series], axis=2)
    train = dates <= "2026-06-30"
    test = ~train
    train_features = set_features(boats[train])
    labels = (np.sort(truth[train], axis=1)[:, None, :] == TRIOS[None, :, :]).all(axis=2).argmax(axis=1)
    rows = np.arange(len(train_features))
    penalty = .008

    def loss(weights):
        logits = train_features @ weights
        norm = logsumexp(logits, axis=1)
        error = np.exp(logits - norm[:, None])
        error[rows, labels] -= 1
        value = np.mean(norm - logits[rows, labels]) + penalty * np.dot(weights, weights)
        grad = np.einsum("nl,nld->d", error, train_features, optimize=True) / len(rows) + 2 * penalty * weights
        return float(value), grad

    fit = minimize(loss, np.zeros(train_features.shape[-1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 250, "ftol": 1e-9})
    if not fit.success:
        raise ValueError(fit.message)
    del train_features
    with np.load(args.frozen, allow_pickle=False) as archive:
        if not np.array_equal(np.asarray(keys, dtype=str)[test], archive["keys"]):
            raise ValueError("Frozen race keys differ")
        target = archive["f_I_direct_trio"]
    q = probabilities(boats[test], fit.x)
    delta = float(np.max(np.abs(q - target)))
    if len(q) != 24078 or delta > 2e-6 or not np.array_equal(q.argmax(axis=1), target.argmax(axis=1)):
        raise ValueError(f"I frozen replay failed: {len(q)} rows, {delta=}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    from independent_live_features import build, indices
    state_manifest = json.loads((args.state / "manifest.json").read_text())
    h = args.state / "history.json.gz"
    if digest(h) != state_manifest["files"]["history.json.gz"]:
        raise ValueError("Shared history checksum mismatch")
    with gzip.open(h, "rt", encoding="utf-8") as stream:
        history = indices(json.load(stream))
    cards = {}
    sampled = {k for k in keys if k[0] >= "2026-12-04"}
    with sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True) as db:
        for d, v, r, lane, reg, grade, national, local, motor, boat in db.execute(
            """SELECT DISTINCT day,venue,race,lane,registration,grade,national,local,motor_rate,boat_rate
               FROM entries WHERE day BETWEEN '2026-12-04' AND '2026-12-06' ORDER BY day,venue,race,lane"""
        ):
            if (d, v, r) not in sampled:
                continue
            row = reg, grade, national, local, motor, boat
            entries = cards.setdefault((d, v, r), {})
            if lane in entries and entries[lane] != row:
                raise ValueError(f"Conflicting adapter card {(d, v, r, lane)}")
            entries[lane] = row
    parity = []
    for i, (d, v, r) in enumerate(keys):
        if d < "2026-12-04":
            continue
        card = cards[d, v, r]
        if any(card[lane][0] != scope["rows"][d, v, r][lane][0] for lane in range(1, 7)):
            raise ValueError(f"Adapter racer identity mismatch {(d, v, r)}")
        z = build(card, v, scope["times"][i], history, date.fromisoformat(d).toordinal())
        parity.append((i, from_live_features(z)))
    if len(parity) < 300:
        raise ValueError("Insufficient adapter parity sample")
    picked = [i for i, _ in parity]
    live = probabilities(np.asarray([z for _, z in parity]), fit.x)
    expected = probabilities(boats[picked], fit.x)
    adapter_delta = float(np.max(np.abs(live - expected)))
    if adapter_delta > 2e-6 or not np.array_equal(live.argmax(axis=1), expected.argmax(axis=1)):
        raise ValueError(f"I adapter parity failed: {adapter_delta=}")
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "weights.json", {"model": "I_direct_trio", "training_through": "2026-06-30", "coefficients": fit.x.tolist()})
    dump(args.output / "parity.json", {
        "historical_probability_rows": len(q), "max_absolute_probability_difference": delta,
        "adapter_rows": len(parity), "adapter_max_absolute_probability_difference": adapter_delta,
        "changed_top_picks": 0, "training_races": len(rows), "shared_history_through": state_manifest["history_through"],
        "training_provenance": digest(source), "frozen_sha256": digest(args.frozen),
        "history_sha256": digest(h),
    })
    print((args.output / "parity.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("research", "database", "exhibition", "code", "weights", "frozen", "state", "output"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
