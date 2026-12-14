"""Read-only forecast-error audit of frozen ABC trace; no retraining or wager selection.
Run from the research branch root: python scripts/abc_error_audit_v1.py
Writes only abc-error-audit-v1/summary.json, refuses to overwrite different results.
"""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path("abc-2026/trace.jsonl.gz")
OUT = Path("abc-error-audit-v1/summary.json")
THRESHOLDS = (0.55, 0.75, 0.45, 0.55)
def audit_row(row):
    group, day, key, pairs, axis, joint_axis, individual_axis, excluded, joint_ex, individual_ex, picks, win, pay = row
    if group != "market":
        return
    if len(win) != 3 or len(set(win)) != 3:
        raise ValueError(f"invalid settled result {day}/{key}")
    pairs = set(pairs)
    axis = set(map(str, axis))
    excluded = set(map(str, excluded))
    first_two = set(win[:2])
    top_three = set(win)
    a, i, e, j = THRESHOLDS
    required = {x for x in axis if joint_axis >= a or individual_axis[x] >= i}
    forbidden = {x for x in excluded if joint_ex >= e or individual_ex[x] >= j}
    pair_ok = win[:2] in pairs
    reverse_ok = win[:2][::-1] in pairs
    axis_fail = bool(required - first_two)
    ex_fail = bool(forbidden & top_three)
    hit = win in picks["B"]
    assert hit == (pair_ok and not axis_fail and not ex_fail), (day, key)
    values = Counter(n=1, pair_exact=int(pair_ok), pair_reverse=int(reverse_ok),
        reverse_only=int(reverse_ok and not pair_ok),
        axis_both_top2=int(axis <= first_two), axis_both_top3=int(axis <= top_three),
        axis_one_top2=int(len(axis & first_two) == 1),
        axis_one_top3=int(len(axis & top_three) == 1),
        axis_neither_top3=int(not (axis & top_three)),
        excluded_in_top3_one=int(len(excluded & top_three) == 1),
        excluded_in_top3_both=int(len(excluded & top_three) == 2),
        excluded_in_top3_none=int(not (excluded & top_three)),
        hit=int(hit))
    if pair_ok:
        values.update(axis_failure=int(axis_fail), exclusion_failure=int(ex_fail),
            both_fail=int(axis_fail and ex_fail),
            axis_only_fail=int(axis_fail and not ex_fail),
            exclusion_only_fail=int(ex_fail and not axis_fail),
            required_axis_third=int(win[2] in required),
            forbidden_third=int(win[2] in forbidden),
            forbidden_first_two=int(bool(forbidden & first_two)))
    values["legacy_" + ("pair" if not pair_ok else "axis" if axis_fail else "exclusion" if not hit else "hit")] += 1
    return day, key, pay, values

def main():
    digest = hashlib.sha256()
    with SOURCE.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    sha = digest.hexdigest()
    if OUT.exists():
        old = json.loads(OUT.read_text())
        if old["source_sha256"] == sha:
            print("Unchanged source; existing audit retained.")
            return
        raise RuntimeError("Different source; use a new versioned output path.")
    stats = defaultdict(Counter)
    seen = set()
    with gzip.open(SOURCE, "rt") as stream:
        for line in stream:
            result = audit_row(json.loads(line))
            if result is None:
                continue
            day, key, pay, counts = result
            identity = (day, key)
            if identity in seen:
                raise ValueError(f"duplicate market race {identity}")
            seen.add(identity)
            phase = "jan_aug" if day < "2026-09-01" else "sep_dec_previously_explored"
            for scope in ("all", "ordinary_actual_payout_under_10000") if pay < 10000 else ("all",):
                for bucket in ("total", "month/" + day[:7], "venue/" + key[:2], "phase/" + phase):
                    stats[scope + "/" + bucket].update(counts)
    ordinary = stats["ordinary_actual_payout_under_10000/total"]
    baseline = json.loads(Path("abc-regular/summary.json").read_text())["miss"]
    for k, v in baseline.items():
        assert ordinary["legacy_" + k] == v, (k, v, ordinary["legacy_" + k])
    assert stats["all/total"]["n"] == len(seen)
    report = dict(version="1", source_sha256=sha, source=str(SOURCE),
        note="Untimed market proxy; actual payout subgroup is retrospective. Agreement and reverse rates are descriptive, not independent forecast probabilities. September-December is previously explored, not untouched validation.",
        conditional_denominator="axis_failure, exclusion_failure, both_fail, axis_only_fail, exclusion_only_fail, required_axis_third, forbidden_third, forbidden_first_two: pair_exact; all other rates use n.",
        counts={k: dict(v) for k,v in sorted(stats.items())})
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"source_sha256": sha, "ordinary": dict(ordinary), "all": dict(stats["all/total"])}, ensure_ascii=False))

if __name__ == "__main__":
    main()
