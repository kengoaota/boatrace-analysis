"""Evaluate pinned models and experimental odds-free quant variants on one race index."""
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from itertools import combinations, permutations
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import sys
import unicodedata

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from v_course_live_adapter import adjust, course_field

ORDERS = np.array(list(permutations(range(6), 3)))
TRIOS = np.array(list(combinations(range(6), 3)))
INDEX = {tuple(row): i for i, row in enumerate(ORDERS)}
TRIO_INDEX = {tuple(row): i for i, row in enumerate(TRIOS)}
GROUP = np.eye(20)[[TRIO_INDEX[tuple(sorted(row))] for row in ORDERS]]
START = "2026-01-01"
TEST = "2026-10-01"
END = "2026-12-08"
LANES = set(range(6))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def field(db, sql, encode):
    rows = defaultdict(lambda: defaultdict(set))
    for day, venue, race, lane, *rest in db.execute(sql, (START, END)):
        rows[day, venue, race][lane].add(encode(rest))
    return rows


def unique(rows, slots):
    if set(rows) == slots and all(len(v) == 1 for v in rows.values()):
        return [next(iter(rows[i])) for i in sorted(slots)]
    return None


def order(value):
    normalized = unicodedata.normalize("NFKC", value)
    parts = normalized.split("-")
    if len(parts) != 3 or any(p not in "123456" or len(p) != 1 for p in parts):
        raise ValueError(f"Malformed payout combination {value!r}")
    return tuple(int(x) - 1 for x in parts)


def integrate(db):
    entries = field(db, """
        SELECT DISTINCT day,venue,race,lane-1,registration,national
        FROM entries WHERE day BETWEEN ? AND ? AND registration>0 AND national IS NOT NULL
        """, tuple)
    finishes = field(db, """
        SELECT DISTINCT day,venue,race,lane-1,registration,finish,course,start
        FROM finishes WHERE day BETWEEN ? AND ?
        """, tuple)
    payouts = defaultdict(lambda: defaultdict(set))
    for d, v, r, m, c, yen in db.execute("""
        SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts
        WHERE day BETWEEN ? AND ? AND market IN ('３連単','３連複','3連単','3連複') AND yen>0
        """, (START, END)):
        m = unicodedata.normalize("NFKC", m)
        o = order(c)
        payouts[d, v, r][m].add((o if m == "3連単" else tuple(sorted(o)), yen))
    cards, settled, history = {}, {}, {}
    counts = Counter()
    for key in db.execute("SELECT day,venue,race FROM races WHERE day BETWEEN ? AND ? ORDER BY 1,2,3", (START, END)):
        counts["annual_races"] += 1
        card = unique(entries.get(key, {}), LANES)
        if card and len({row[0] for row in card}) == 6:
            cards[key] = card
        else:
            counts["entry_missing_or_conflicting"] += 1
        result = unique(finishes.get(key, {}), LANES)
        if result and set(x[1] for x in result) == set(range(1, 7)):
            if key in cards and [row[0] for row in card] != [row[0] for row in result]:
                counts["entry_result_identity_conflicts"] += 1
                continue
            if set(x[2] for x in result) == set(range(1, 7)):
                history[key] = result
        p = payouts.get(key, {})
        a, b = p.get("3連単", set()), p.get("3連複", set())
        if len(a) != 1 or len(b) != 1:
            counts["payout_missing_or_nonstandard"] += 1
            continue
        (win, paid), = a
        (trio, trio_paid), = b
        if len(set(win)) != 3 or tuple(sorted(win)) != trio:
            counts["payout_order_conflicts"] += 1
            continue
        if result and set(row[1] for row in result) == set(range(1, 7)):
            if tuple(sorted(LANES, key=lambda i: result[i][1])[:3]) != win:
                counts["finish_payout_conflicts"] += 1
                continue
        settled[key] = INDEX[win], paid, TRIO_INDEX[trio], trio_paid
    counts.update(cards=len(cards), settled=len(settled), course_history_races=len(history))
    return cards, settled, history, dict(counts)


def scores(q, truth, payout, orders):
    if not len(q):
        return {"n": 0}
    if q.shape != (len(truth), len(orders)) or not np.all(np.isfinite(q)) or np.any(q < 0) or not np.allclose(q.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid probability distribution")
    prediction = q.argmax(axis=1)
    chosen, actual = orders[prediction], orders[truth]
    overlap = (chosen[:, :, None] == actual[:, None, :]).any(axis=2).sum(axis=1)
    hit = prediction == truth
    paid = int(payout[hit].sum())
    pct = lambda value: round(100 * float(np.mean(value)), 4)
    result = dict(n=len(q), hit_pct=pct(hit), exactly_2_pct=pct(overlap == 2),
                  at_least_2_pct=pct(overlap >= 2), all_3_pct=pct(overlap == 3),
                  lane1_in_pick_pct=pct((chosen == 0).any(axis=1)),
                  investment=100 * len(q), payout=paid, profit=paid - 100 * len(q),
                  roi_pct=round(paid / len(q), 4))
    if len(orders) == 120:
        result.update(position_hit_pct=[pct(chosen[:, i] == actual[:, i]) for i in range(3)],
                      lane1_first_pick_pct=pct(chosen[:, 0] == 0),
                      lane1_first_actual_pct=pct(actual[:, 0] == 0),
                      lane1_first_mean_probability_pct=pct(q[:, orders[:, 0] == 0].sum(axis=1)))
    return result


def metrics(keys, q, settled, trio=False):
    data = np.array([settled[k] for k in keys], dtype=int).reshape(-1, 4)
    col = 2 if trio else 0
    return scores(q, data[:, col], data[:, col + 1], TRIOS if trio else ORDERS)


def frozen(inputs, cards, settled, histories):
    base = np.load(inputs / "independent/independent-market-probabilities.npz", allow_pickle=False)
    keys = [(str(d), int(v), int(r)) for d, v, r in base["keys"]]
    if len(set(keys)) != len(keys) or any(k not in settled for k in keys):
        raise ValueError("Frozen race identity or settlement missing")
    if any(tuple(settled[k][j] for j in (0, 2)) != (int(base["truth3t"][i]), int(base["truth3f"][i])) for i, k in enumerate(keys)):
        raise ValueError("Official result differs from frozen labels")
    test = np.array([k[0] >= TEST for k in keys])
    ordered_keys = [k for k, keep in zip(keys, test) if keep]
    reports = {}
    for name in base.files:
        if name.startswith("t_"):
            reports[name[2:]] = metrics(ordered_keys, base[name][test], settled)
    if sorted(name[0] for name in reports) != list("ABCDEFGH"):
        raise ValueError("Missing A–H ordered outputs")
    reports["I_direct_trio"] = metrics(ordered_keys, base["f_I_direct_trio"][test], settled, trio=True)
    for kind, file in (("Q", "conditional-context"), ("T", "multiwindow-trend"), ("U", "conditional-mixture")):
        with np.load(inputs / f"{kind}/{file}-probabilities.npz", allow_pickle=False) as archive:
            if not np.array_equal(base["keys"], archive["keys"]):
                raise ValueError(f"{kind} race index differs")
            reports[kind] = metrics(ordered_keys, archive["q3t"][test], settled)
            if kind == "T":
                t3 = archive["q3t"][test]
    params_path = inputs / "v/course_migration_0.01.json"
    params = read(params_path)
    if params["prior_sha256"] != digest(inputs / "T/multiwindow-trend-probabilities.npz"):
        raise ValueError("V's T3 provenance mismatch")
    history = defaultdict(deque)
    days = defaultdict(list)
    wanted = defaultdict(list)
    for key, result in histories.items():
        days[key[0]].append((key, result))
    for i, key in enumerate(ordered_keys):
        wanted[key[0]].append((i, key))
    matrix = np.empty_like(t3, dtype=float)
    for day in sorted(days.keys() | wanted.keys()):
        stamp = date.fromisoformat(day).toordinal()
        for i, key in wanted[day]:
            card = cards.get(key)
            if not card:
                raise ValueError(f"V race missing verified card: {key}")
            regs = [row[0] for row in card]
            for reg in regs:
                while history[reg] and history[reg][0][0] < stamp - 90:
                    history[reg].popleft()
            z = course_field(regs, history, stamp)
            matrix[i] = adjust(t3[i], z, ORDERS, params, "T3_frozen", True)
        for key, result in days[day]:
            for lane, (reg, finish, course, start) in enumerate(result, 1):
                history[reg].append((stamp, lane, finish, course, start if start is None or 0 <= start <= .5 else None))
    reports["V_reconstructed"] = metrics(ordered_keys, matrix, settled)
    return reports


def plackett(ratings):
    a, b, c = ORDERS.T
    w = np.exp(ratings - ratings.max(axis=1, keepdims=True))
    total = w.sum(axis=1, keepdims=True)
    return w[:, a] / total * w[:, b] / (total - w[:, a]) * w[:, c] / (total - w[:, a] - w[:, b])


def quant(cards, settled, course_history):
    """Fixed coefficients and a weekly venue selector on the identical full settled cohort."""
    weights = np.array([[0, 0], [.45, 0], [.45, .65], [.7, .65], [.45, 1.2]])
    lane_prior = np.log([.55, .145, .12, .095, .055, .035])
    fixed = 2
    days = defaultdict(list)
    for k in settled:
        days[k[0]].append(k)
    finishes = defaultdict(list)
    for k, rows in course_history.items():
        finishes[k[0]].extend((reg, finish) for reg, finish, *_ in rows)
    form = defaultdict(deque)
    losses = defaultdict(deque)
    plans = {}
    chosen = [[], []]
    keys = []
    coverage = Counter()
    plans_rows = []
    for day in sorted(days.keys() | finishes.keys()):
        d = date.fromisoformat(day)
        week = d - timedelta(days=d.weekday())
        for k in days[day]:
            v = k[1]
            card = cards.get(k)
            prior = losses[v]
            while prior and prior[0][0] < week - timedelta(days=28):
                prior.popleft()
            if (week, v) not in plans:
                eligible = [z for when, z in prior if when < week]
                choice = fixed
                if len(eligible) >= 100:
                    average = np.mean(eligible, axis=0)
                    best = int(average.argmin())
                    if average[fixed] - average[best] >= .02:
                        choice = best
                plans[week, v] = choice
                if day >= TEST:
                    plans_rows.append({"week": str(week), "venue": v, "rule": choice, "training_n": len(eligible),
                                       "training_max": max((str(when) for when, _ in prior if when < week), default=None)})
            skill, recent = np.zeros(6), np.zeros(6)
            if card:
                skill = np.array([n for _, n in card])
                skill -= skill.mean()
                for lane, (reg, _) in enumerate(card):
                    seq = form[reg]
                    while seq and seq[0][0] < d - timedelta(days=30):
                        seq.popleft()
                    recent[lane] = sum(3.5-f for _, f in seq) / (len(seq) + 12)
                recent -= recent.mean()
            q = plackett(lane_prior[None, :] + weights[:, :1] * skill + weights[:, 1:] * recent)
            if day >= TEST:
                keys.append(k)
                chosen[0].append(q[fixed])
                chosen[1].append(q[plans[week, v]])
                coverage["cards" if card else "lane_prior_fallback"] += 1
            # Only earlier weeks can consume these losses.
            if card:
                prior.append((d, -np.log((q @ GROUP)[:, settled[k][2]])))
        for reg, finish in finishes[day]:
            form[reg].append((d, finish))
    output = {}
    for name, q in zip(("fixed_candidate", "weekly_candidate"), chosen):
        q = np.asarray(q)
        output[name] = {"trifecta": metrics(keys, q, settled), "trio": metrics(keys, q @ GROUP, settled, trio=True)}
    return {"methods": output, "coverage": dict(coverage), "weekly_choices": dict(Counter(x["rule"] for x in plans_rows)),
            "plan": plans_rows, "coefficients": weights.tolist(), "fixed_rule": fixed}


def main(inputs, out):
    db_path = inputs / "boatrace_master.sqlite"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Corrupt database")
        cards, settled, history, coverage = integrate(db)
    reports = frozen(inputs, cards, settled, history)
    quant_report = quant(cards, settled, history)
    plan = quant_report.pop("plan")
    if not plan or any(x["training_max"] and x["training_max"] >= x["week"] for x in plan):
        raise ValueError("Weekly selection contains future results")
    old_fixed = read(inputs / "fixed/manifest.json")
    old_weekly = read(inputs / "weekly/weekly-replay-report.json")
    exhibit = read(inputs / "exhibition/historical-exhibition-summary.json")
    report = {"scope": [START, END], "evaluation_from": TEST, "coverage": coverage,
              "exhibition_previous_audit": {k: exhibit[k] for k in ("end", "matched_result_races", "missing_preview_races")},
              "frozen_replay": reports, "quant": quant_report,
              "legacy": {"fixed_history_through": old_fixed["history_through"], "weekly_replay_n": old_weekly["n"]},
              "policy": {"frozen_replay": "Retrospective; historical exhibition time not authenticated for every race",
                         "quant": "New odds-free research candidates; every settled race evaluated, missing card uses lane prior.",
                         "history": "Only previous calendar days enter runner features; weekly training ends before the test week."}}
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "report.json", report)
    dump(out / "weekly-plan.json", plan)
    dump(out / "manifest.json", {"schema": 1, "signature": os.environ["AUDIT_SIGNATURE"],
         "source_commit": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"],
         "parent_generation": os.getenv("PARENT_GENERATION") or None,
         "input_hashes": {str(p.relative_to(inputs)): digest(p) for p in sorted(inputs.rglob("*"))
                          if p.is_file() and p.suffix in (".npz", ".zst", ".json") and ".git" not in p.parts},
         "files": {name: digest(out / name) for name in ("report.json", "weekly-plan.json")}})
    verify(out)
    print(json.dumps({k: v for k, v in report.items() if k != "quant"} | {"quant": quant_report["methods"]}, ensure_ascii=False))


def verify(out):
    manifest = read(out / "manifest.json")
    for name, sha in manifest["files"].items():
        if digest(out / name) != sha:
            raise ValueError(f"Invalid saved checksum: {name}")
        read(out / name)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
