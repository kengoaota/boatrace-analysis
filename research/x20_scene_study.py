"""Chronological virtual replay. Never publish, dispatch or change the saved X20."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from random import Random
import gzip
import json
import os

from x20_scene_rules import History, predict
from x20_scene_source import stage, pins, digest, encode, FIRST, LAST
from x20_replay_cash import settle


class Evidence:
    """Only score prior locked alternatives whose payouts were already available."""
    def __init__(self):
        self.total = Counter()
        self.day = Counter()
        self.venue = Counter()

    def add(self, day, venue, y, plans):
        ref, alt = plans
        if set(ref) == set(alt):
            return
        e = dict(y, day=day, v=venue)
        a, b = settle(e, ref), settle(e, alt)
        gain = b[3]-a[3]
        self.total.update(n=1, gain=gain, hits=int(b[4] > 0)-int(a[4] > 0))
        self.day[day] += gain
        self.venue[venue] += gain

    def decision(self):
        t = self.total
        margin = t["gain"] - max([0, *self.day.values(), *self.venue.values()])
        ok = (t["n"] >= 30 and len(self.day) >= 5 and len(self.venue) >= 3
              and t["hits"] >= 0 and margin > 0)
        return dict(use=ok, n=t["n"], days=len(self.day), venues=len(self.venue),
                    hit_difference=t["hits"], gain=t["gain"], margin=margin)


def freeze(data):
    h = History()
    evidence = defaultdict(Evidence)
    predictions, outcomes, inputs, audit = {}, {}, {}, {}
    pending = []
    for d, rows in sorted(data.items()):
        dawn = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        remaining = []
        for prev, k, y in pending:
            v = k[:2]
            if y["known"] < dawn and prev < d:
                h.learn(prev, v, y)
                p = predictions.get(prev, {}).get(k)
                if p:
                    for m in ("E", "T"):
                        evidence[p["rule"],m].add(prev, v, y, p["plans"][m])
            else:
                remaining.append((prev, k, y))
        pending = remaining
        if d >= FIRST:
            c = Counter(scheduled=len(rows))
            inputs[d] = digest({k:a for k,(a,_) in rows.items()})
            predictions[d] = {}
            for k, (a, _) in sorted(rows.items()):
                if "missing" in a:
                    c[a["missing"]] += 1
                    continue
                assert a["m"] in (5, 8) and a["x_commit"] <= a["at"]
                p = predict(d, k[:2], a, h)
                p["evidence"] = {}
                for m in ("E", "T"):
                    check = evidence[p["rule"],m].decision()
                    p["evidence"][m] = check
                    ref, alt = p["plans"][m]
                    p["plans"]["gate_"+m] = [ref, alt if check["use"] else ref]
                predictions[d][k] = p
                c["T"+str(a["m"])] += 1
                if a.get("provenance"):
                    c["weather_"+a["provenance"][0]] += 1
                    p["weather_source"] = a["provenance"]
                for name in ("entry", "ex", "weather", "book"):
                    c["missing_"+name] += not a[name]
            audit[d] = c
        # Only after the entire day is locked can its results enter the queue.
        outcomes[d] = {}
        for k, (_, y) in rows.items():
            outcomes[d][k] = y
            if y.get("known"):
                pending.append((d, k, y))
            if d >= FIRST:
                if "missing" in y:
                    c["result_"+str(y["missing"])] += 1
                else:
                    c["confirmed"] += 1
                    if k in predictions[d]:
                        c["matched"] += 1
                        c["refund_races"] += bool(y["refund"])
    return predictions, outcomes, inputs, audit


def score(predictions, outcomes):
    settled = []
    for day, rows in predictions.items():
        for k, p in rows.items():
            y = outcomes[day][k]
            if "missing" in y:
                continue
            v = k[:2]
            e = dict(y, day=day, v=v)
            plans = {}
            for key, (ref, alt) in p["plans"].items():
                a, b = settle(e, ref), settle(e, alt)
                assert a[2] == b[2] and len(ref[0]) == len(alt[0])
                plans[key] = (a[2], a[4], a[5], b[4], b[5], set(ref) != set(alt))
            settled.append(dict(day=day, venue=v, key=k, rule=p["rule"], dry=p["dry_rule"], plans=plans,
                                axis=p["axis"], dry_axis=p["dry_axis"], style=y.get("style",""),
                                win=y["w"], pay=y["pay"], six=p["six"], synthetic=p["synthetic"],
                                weather=p["weather"], share=p["share"]))
    return settled


def pct(x, n):
    return round(100*x/n, 2) if n else None


def stats(rows, name):
    group = [e["plans"][name] for e in rows if name in e["plans"]]
    total = sum(r[0] for r in group)
    def one(i):
        prize = sorted([r[i] for r in group], reverse=True)
        refund = sum(r[i+1] for r in group)
        gross = sum(prize)+refund
        hits = sum(t > 0 for t in prize)
        return dict(hits=hits, hit=pct(hits,len(group)), roi=pct(gross,total),
                    net=gross-total, refunds=refund, no10=pct(gross-sum(prize[:10]),total))
    return dict(n=len(group), changed=sum(r[-1] for r in group), cost=total,
                ref=one(1), alt=one(3), gain=sum(r[3]+r[4]-r[1]-r[2] for r in group),
                won=sum(r[3]>0 and not r[1] for r in group), lost=sum(r[1]>0 and not r[3] for r in group))


def brief(g, name):
    a = stats(g, name)
    return [a["n"], a["changed"], a["ref"]["hits"], a["alt"]["hits"],
            a["ref"]["roi"], a["alt"]["roi"], a["gain"]]


def stress(group, method, field):
    buckets = defaultdict(Counter)
    days = sorted({e["day"] for e in group})
    for e in group:
        stake, p, r, q, s, _ = e["plans"][method]
        key = e[field] if field == "venue" else days.index(e["day"])//3
        buckets[key].update(cost=stake, gross=q+s, delta=q+s-p-r)
    parts = list(buckets.values())
    if len(parts) < 2:
        return {}
    rng = Random(1231)
    samples, delta = [], []
    for _ in range(3000):
        g = rng.choices(parts, k=len(parts))
        samples.append(pct(sum(a["gross"] for a in g), sum(a["cost"] for a in g)))
        delta.append(sum(a["delta"] for a in g))
    def ci(a):
        s = sorted(a)
        return [s[74], s[2924]]
    return dict(roi=ci(samples), delta=ci(delta), blocks=len(parts))


def robustness(g, key):
    a = stats(g, key)
    for field in ("day", "venue"):
        a[field] = stress(g, key, field)
        nets = Counter()
        for e in g:
            cost, _, _, p, r, _ = e["plans"][key]
            nets[e[field]] += p+r-cost
        a["without_best_"+field] = sum(nets.values())-max([0]+list(nets.values()))
    return a


def characteristics(outcomes, days):
    hist = History()
    tests = defaultdict(Counter)
    for d in days:
        for k, y in outcomes[d].items():
            if not y.get("racers") or y.get("refund"):
                continue
            hist.learn(d, k[:2], y)
            w = y["w"]
            if w[0] in "24":
                c = tests[w[0]+y["style"]]
                c["n"] += 1
                c["linked"] += (w[1] != "1" if w[0] == "2" else "5" in w[1:])
    venues = {v:[c[k] for k in ("n","inside","center","sweep","pass")] for v,c in hist.venue.items()}
    players = {pid+"-"+str(course):dict(c) for (pid,course),c in hist.player.items()}
    return venues, tests, players


def diagnostics(g):
    """Identify the predicted event separately from ticket coverage or payout."""
    out = {}
    for prefix in ("", "dry_"):
        for name, lane, style in (("sweep2","2","まくり"), ("sweep45","4","まくり"),
                                  ("pass2","2","差し"), ("inside","1","逃げ")):
            signal = lambda e: e["dry" if prefix else "rule"] == name
            eligible = [e for e in g if e["style"]]
            event = lambda e: e["win"][0] == lane and e["style"] == style
            called = [e for e in eligible if signal(e)]
            out[prefix+name] = dict(calls=len(called), hit=sum(map(event,called)),
                                    events=sum(map(event,eligible)), evaluated=len(eligible),
                                    head=sum(e["win"][0] == lane for e in called))
        for name in ("xplus_short", "st_attack", "center"):
            called = [e for e in g if e["style"] and e["dry" if prefix else "rule"] == name]
            out[prefix+name] = dict(calls=len(called),
                hit=sum(e["style"] == "まくり" and e["win"][0] == e[prefix+"axis"] for e in called))
    return out


def report(rows):
    methods = sorted(set().union(*(r["plans"] for r in rows)))
    def group(field, prefix=""):
        groups = defaultdict(list)
        for r in rows:
            groups[field(r)].append(r)
        return {k:[brief(g, prefix+"E"), brief(g, prefix+"T")] for k, g in sorted(groups.items())}
    def six(flag):
        g = [r for r in rows if r["six"] == flag]
        return [len(g), sum("6" in r["win"][:2] for r in g), sum("6"==r["win"][2] for r in g)]
    common = ("E","T","dry_E","dry_T","gate_E","gate_T")
    return dict(all={m:robustness(rows,m) for m in common},
                side={m:stats(rows,m) for m in methods if m not in common},
                dry=group(lambda r:r["dry"], "dry_"), dry_venue=group(lambda r:r["venue"], "dry_"),
                gate=group(lambda r:r["rule"], "gate_"),
                rule=group(lambda r:r["rule"]), venue=group(lambda r:r["venue"]), day=group(lambda r:r["day"]),
                synthetic=group(lambda r:"missing" if not r["synthetic"] else
                                "under3" if r["synthetic"] < 3 else "3to5" if r["synthetic"] < 5 else "5plus"),
                payout=group(lambda r:"low" if r["pay"]<3000 else "mid" if r["pay"]<10000 else "high"),
                six=[six(True), six(False)])


def emit(k, v):
    print("REP", k, encode(v).decode(), flush=True)


def main():
    data = stage()
    predictions, outcomes, inputs, audit = freeze(data)
    out = Path("scene-results")
    out.mkdir(exist_ok=True)
    (out/"predictions.json.gz").write_bytes(gzip.compress(encode(predictions), mtime=0))
    rows = score(predictions, outcomes)
    assert len(rows) == sum(c["matched"] for c in audit.values()) > 0
    summary = dict(pins=pins(), input_hash=digest(inputs), daily_hash=inputs,
                   prediction=digest(predictions), settlement=digest(outcomes), coverage=audit,
                   source=os.getenv("GITHUB_SHA"), run=os.getenv("GITHUB_RUN_ID"), virtual_only=True)
    for name, cond in [("archive", lambda d:d <= LAST), ("later", lambda d:d > LAST)]:
        g = [r for r in rows if cond(r["day"])]
        days = {d:c for d,c in audit.items() if cond(d)}
        if not days:
            continue
        result = report(g)
        result["event"] = diagnostics(g)
        result["counts"] = sum(days.values(), Counter())
        result["courses"], result["styles"], players = characteristics(outcomes, days)
        result["player_counts"] = [len(set(k[:4] for k in players)),len(players),
                                   sum(c["n"] >= 2 for c in players.values())]
        result["profiles"] = {}
        for course, style in [(1,"逃げ"),(2,"差し"),(2,"まくり"),(4,"まくり"),(6,"podium")]:
            keys = [key for key in players if key.endswith("-"+str(course))]
            if not keys:
                continue
            # Use the most frequently observed entry with at least one occurrence.
            seen = [k for k in keys if players[k].get(style)]
            if seen:
                key = min(seen,key=lambda k:(-players[k]["n"],k))
                c = players[key]
                result["profiles"][str(course)+style] = [key,c["n"],round(c["rank"]/c["n"],2),
                                                          c.get("win",0),c[style],c["podium"]]
        (out/(name+"-players.json.gz")).write_bytes(gzip.compress(encode(players), mtime=0))
        result["scheduled"] = {f"{i:02}":sum(k.startswith(f"{i:02}-") for d in days for k in data[d])
                               for i in range(1,25)}
        assert sum(result["scheduled"].values()) == result["counts"]["scheduled"]
        assert sum(a[0][0] for a in result["venue"].values()) == result["counts"]["matched"]
        for j, m in enumerate(("E","T")):
            for table in ("rule","day","venue"):
                assert sum(a[j][6] for a in result[table].values()) == result["all"][m]["gain"]
        result["weather_source"] = Counter(r.get("weather_source",["missing"])[0]
                                           for d in days for r in predictions[d].values())
        summary[name] = result
        for k, v in result.items():
            emit(name+"_"+k, v)
    emit("hash", {k:summary[k] for k in ("input_hash", "prediction", "settlement", "source", "run")})
    emit("date_hashes", {d:[inputs[d],digest(predictions[d]),digest(outcomes[d])] for d in inputs})
    (out/"summary.json").write_bytes(encode(summary))
    (out/"settled.json.gz").write_bytes(gzip.compress(encode(rows), mtime=0))
    from x20_scene_focus import run
    run(data, predictions, outcomes, inputs, audit, out)
    emit("complete", True)


if __name__ == "__main__":
    main()
