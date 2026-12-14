"""Descriptive audit of existing, frozen 5-method forecasts; no new candidates."""
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from abc_error_audit_v1 import audit_row

SOURCE = Path("abc-regular/trace.jsonl.gz")
OUT = Path("abc-live-error-audit-v1/summary.json")

def wilson(k, n):
    if not n:
        return None
    z = 1.95996398454
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [round(100*p,2), round(100*max(0,center-half),2), round(100*min(1,center+half),2)]

def main():
    sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if OUT.exists():
        if json.loads(OUT.read_text())["source_sha256"] == sha:
            print("Same frozen trace; no reprocessing.")
            return
        raise RuntimeError("Changed source requires a versioned output path.")
    rows = defaultdict(dict)
    with gzip.open(SOURCE,"rt") as stream:
        for line in stream:
            row = json.loads(line)
            group = row[0]
            if group not in ("live4","fit84","later4"):
                continue
            key = tuple(row[1:3])
            if key in rows[group]:
                raise ValueError(f"Duplicate: {group}/{key}")
            rows[group][key] = row[1:]
    assert not set(rows["fit84"]) & set(rows["later4"])
    assert {**rows["fit84"], **rows["later4"]} == rows["live4"]
    baseline = json.loads(Path("abc-regular/summary.json").read_text())["live"]
    counts, intervals = {}, {}
    fields = ("pair_exact","reverse_only","axis_both_top2","axis_both_top3",
              "axis_neither_top3","excluded_in_top3_none","hit")
    for group, entries in sorted(rows.items()):
        stats = Counter()
        for row in entries.values():
            _, _, _, values = audit_row(["market", *row])
            stats.update(values)
        assert stats["n"] == baseline[group+"/B"]["n"]
        assert stats["hit"] == baseline[group+"/B"]["hits"]
        assert stats["pair_exact"] == baseline[group+"/all"]["hits"]
        counts[group] = dict(stats)
        intervals[group] = {k: wilson(stats[k],stats["n"]) for k in fields}
    OUT.parent.mkdir(exist_ok=True)
    report = dict(version=1,source_sha256=sha,counts=counts,
        rate_percent_and_wilson95=intervals,
        note="Frozen previously saved rows, not a fresh independent trial. Fit84 is development; later4 is outside the first eight but not proof of prospective publication. Agreement is not a calibrated probability. Small n and correlated races limit Wilson intervals; these are illustrative binomial intervals.")
    with OUT.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False))
if __name__ == "__main__":
    main()
