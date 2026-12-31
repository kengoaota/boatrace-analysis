"""Equal-budget, two-signal X20 replay. All dated inputs are locked by scene_source."""
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
import gzip
import json
import os

from x20_rank_features import ordered, TRIPLES
from x20_replay_cash import settle
from x20_scene_rules import ORDERS, xplus, blend
from x20_scene_source import LAST, digest, encode
from x20_scene_study import stats, brief, robustness, pct

SIX = [p for p in ORDERS if p[0] in "12" and p[2] == "6"]
TARGET = ("tilt6", "st_attack")
EIGHT = ("one", "two", "split", "mixed_signal", "market", "mix", "mix_plus")
FIVE = ("market2", "mix2")


def ranks(weights):
    pairs = Counter()
    for p in ORDERS:
        pairs[p[:2]] += weights[p]
    def rank(s):
        return sorted(s, key=lambda t:(-s[t], t))
    return rank(weights), rank(pairs)


def controls(p, obs):
    """A 2x2 descriptive control; retain prior signal priority and safety conditions."""
    if p["rule"] not in ("tilt6", "inside", "neutral"):
        return None
    ex = obs["ex"]
    tilt = ex["6"][2]
    try:
        val = float(tilt)
    except (TypeError, ValueError):
        return None
    if not -1 <= val <= 4:
        return None
    fast = sum(a[0] < ex["6"][0] for a in ex.values()) < 3
    return ("tilt" if val == -.5 else "other") + ("_fast" if fast else "_slow")


def predict(p, obs):
    """No settlement fields, payout or realized ranks. Do not change the prior predictions."""
    model = dict(zip(ORDERS, obs["prob"], strict=True))
    ranked, pairs = ranks(model)
    base, exact = p["plans"]["T"][0], p["plans"]["E"][0]
    assert ranked[:8] == base and pairs[:5] == exact
    book = obs["book"]
    market = ordered(book, TRIPLES)
    if market:
        _, m2 = ranks({t:1/book[t] for t in ORDERS})
        mixed, b2 = ranks({t:sqrt(model[t]/book[t]) for t in ORDERS})
    else:
        market, m2 = ranked, pairs
        mixed, b2 = ranked, pairs
    name, x = p["rule"], p["axis"]
    signal = name in TARGET
    cmp = {}
    def add(k, ref, q):
        assert len(set(ref)) == len(ref) == len(q) == len(set(q))
        assert all(t in model if len(t)==3 else t in pairs for t in q)
        cmp[k] = [ref, q]
    add("market",base,market[:8])
    add("market2",exact,m2[:5])
    add("mix",base,mixed[:8])
    add("mix2",exact,b2[:5])
    ctrl = controls(p,obs)
    if ctrl:
        add("control",base,SIX)
    if signal:
        pool = SIX if name == "tilt6" else xplus(x)
        assert set(pool) == set(p["plans"][name][1])
        add("full",ranked[:len(pool)],pool)
        if name == "st_attack":
            for k, h in (("escape","1"),("attack",x)):
                add(k,base,[t for t in pool if t[0] == h])
        elif name == "tilt6":
            for h in "12":
                add("head"+h,ranked[:4],[t for t in pool if t[0] == h])
        options = [t for t in ranked if t in pool]
        coupled = [t for t in mixed if t in pool]
        # Test the marginal value of one seat, two seats, and one ticket per leader.
        leads = ("1","2") if name == "tilt6" else ("1",x)
        split = [next(t for t in options if t[0] == h and t not in base[:6]) for h in leads
                 if any(t[0] == h and t not in base[:6] for t in options)]
        alt = dict(one=blend(base,options,1),two=blend(base,options,2),
                   split=blend(base,split,2), mixed_signal=blend(base,coupled,2),
                   mix_plus=blend(mixed[:8],coupled,2))
        assert alt["two"] == p["plans"]["T"][1]
    else:
        alt = dict(one=base, two=base, split=base, mixed_signal=base, mix_plus=mixed[:8])
    for k, q in alt.items():
        add(k,base,q)
    add("increment",mixed[:8],alt["mix_plus"])
    if ctrl or signal:
        pool = xplus(x) if name == "st_attack" else SIX
        # Total probability assigned by inverse odds to each formation.
        mass = sum(1/book[t] for t in pool)/sum(1/book[t] for t in sorted(book)) if book else None
    else:
        mass = None
    ex = obs["ex"]
    r6 = p["profile"]["racers"].get("6")
    return dict(cmp=cmp, rule=name, axis=x, ctrl=ctrl, price=bool(book), mass=mass,
                market=p["share"], inside=p["profile"]["strong_in"], t=p["minute"],
                wind=p["weather"][0] if p["weather"] else None,
                rank6=1+sum(a[0]<ex["6"][0] for a in ex.values()) if ex else None,
                fast6=(r6["rank"]<=3 if r6 and r6["n"]>=2 else None))


def settle_all(locked, outcomes):
    result = []
    for d, group in locked.items():
        for k, p in group.items():
            y = outcomes[d][k]
            if "missing" in y:
                continue
            e = dict(y,day=d,v=k[:2])
            plans = {}
            for name, (ref, alt) in p["cmp"].items():
                a, b = settle(e, ref), settle(e, alt)
                assert a[2] == b[2]
                plans[name] = (a[2],a[4],a[5],b[4],b[5],set(ref)!=set(alt))
            result.append(dict(day=d,venue=k[:2],key=k,plans=plans,win=e["w"],
                               **{name:v for name,v in p.items() if name!="cmp"}))
    return result


def details(g, key):
    a = robustness(g,key)
    wins = sorted([e["plans"][key][3] for e in g],reverse=True)
    gross = a["cost"]+a["alt"]["net"]
    a["no1"] = pct(gross-sum(wins[:1]),a["cost"])
    a["no3"] = pct(gross-sum(wins[:3]),a["cost"])
    a["top"] = wins[:3]
    a["days"] = len({e["day"] for e in g})
    a["venues"] = len({e["venue"] for e in g})
    return a


def groups(rows, f, method):
    sub = defaultdict(list)
    for r in rows:
        sub[str(f(r))].append(r)
    return {k:brief(v,method) for k,v in sorted(sub.items())}


def breakdown(g, method):
    return dict(period=groups(g,lambda r:"early" if r["day"] <= "2026-12-19" else "late",method),
                venue=groups(g,lambda r:r["venue"],method),
                inside=groups(g,lambda r:r["inside"],method),
                mass=groups(g,lambda r:"unknown" if r["market"] is None else
                            "spread" if r["market"]<=.35 else "normal",method),
                wind=groups(g,lambda r:"unknown" if r["wind"] is None else "low" if r["wind"]<=2 else "high",method))


def matched(rows):
    # No pairing on realized wins. One control per case, no replacement.
    # Compare in the same venue, exhibition-rank band and +/- 3 percentage points
    # of the pre-race market probability of the 8-ticket formation.
    eligible = [e for e in rows if e["ctrl"] in ("tilt_fast","other_fast") and e["mass"] is not None]
    pick = sorted([r for r in eligible if r["ctrl"]=="tilt_fast"],key=lambda r:(r["day"],r["key"]))
    donors = {(r["day"],r["key"]):r for r in eligible if r["ctrl"]=="other_fast"}
    linked = []
    for r in pick:
        options = [(abs(r["mass"]-q["mass"]),k) for k,q in donors.items()
                   if q["venue"]==r["venue"] and q["rank6"]==r["rank6"]
                   and abs(r["mass"]-q["mass"])<=.03]
        if options:
            _, k = min(options)
            linked.append((r,donors.pop(k)))
    return linked


def compare(g):
    def snapshot(rows):
        return dict(third=sum(e["win"][2]=="6" for e in rows),cash=stats(rows,"control"),
                    mean_mass=pct(sum(e["mass"] for e in rows if e["mass"] is not None),
                                  sum(e["mass"] is not None for e in rows)))
    controls = {k:snapshot([e for e in g if e["ctrl"]==k]) for k in
                ("tilt_fast","tilt_slow","other_fast","other_slow")}
    links = matched(g)
    paired = [snapshot([a[i] for a in links]) for i in (0,1)]
    result = dict(all={m:details(g,m) for m in (*EIGHT,*FIVE,"increment")},
                  controls=controls, matched=paired,
                  prices=sum(r["price"] for r in g),
                  both_periods={m:groups(g,lambda r:"early" if r["day"]<="2026-12-19" else "late",m)
                                for m in (*EIGHT,*FIVE)},
                  by_venue={m:groups(g,lambda r:r["venue"],m) for m in ("mix2","mix","mix_plus")})
    for name in TARGET:
        part = [r for r in g if r["rule"]==name]
        side = ("head1","head2") if name=="tilt6" else ("escape","attack")
        x = {k:details(part,k) for k in ("full",*side)}
        x["cuts"] = breakdown(part,"full")
        x["fast6"] = groups(part,lambda e:e["fast6"],"full")
        x["changed"] = {m:brief(part,m) for m in (*EIGHT,"increment")}
        x["major"] = sorted([[e["plans"]["full"][3],e["day"],e["key"],e["win"]]
                            for e in part if e["plans"]["full"][3]],reverse=True)[:3]
        assert x["full"]["alt"]["hits"]==sum(x[k]["alt"]["hits"] for k in side)
        assert x["full"]["alt"]["net"]==sum(x[k]["alt"]["net"] for k in side)
        result[name] = x
    assert result["all"]["mix_plus"]["gain"] == result["all"]["mix"]["gain"] + result["all"]["increment"]["gain"]
    return result


def run(data, predictions, outcomes, inputs, audit, out):
    prior = json.loads(Path("research/results/x20_scene_20261231.json").read_bytes())
    before = prior["date_hashes"]
    locked = {}
    hashes = {}
    for d, group in predictions.items():
        if d <= LAST:
            assert [inputs[d],digest(group),digest(outcomes[d])] == before[d], d
        locked[d] = {k:predict(p, data[d][k][0]) for k,p in group.items()}
        hashes[d] = [inputs[d],digest(locked[d]),digest(outcomes[d])]
    assert before.keys() <= locked.keys()
    (out/"focus-predictions.json.gz").write_bytes(gzip.compress(encode(locked),mtime=0))
    rows = settle_all(locked,outcomes)
    summary = dict(daily=hashes,input=digest(inputs),prediction=digest(locked),settlement=digest(outcomes),
                   rule_commit=os.getenv("GITHUB_SHA"),run=os.getenv("GITHUB_RUN_ID"), virtual_only=True)
    for tag in ("archive","transition","forward"):
        # New variants were designed during Dec 31. Only complete future dates
        # beginning Jan 1 can count as out-of-time for this comparison.
        days = {d for d in locked if ("archive" if d<=LAST else
                "transition" if d=="2026-12-31" else "forward") == tag}
        if not days:
            continue
        group = [r for r in rows if r["day"] in days]
        report = compare(group)
        report["coverage"] = sum((audit[d] for d in days),Counter())
        assert report["coverage"]["matched"] == len(group)
        if tag == "archive":
            for k in TARGET:
                ref = prior["side"][k]
                assert all(report[k]["full"][j] == ref[j] for j in ref), k
            assert report["all"]["mix"]["ref"] == prior["all"]["T"]["ref"]
            assert report["all"]["mix2"]["ref"] == prior["all"]["E"]["ref"]
        summary[tag] = report
        for k,v in report.items():
            if k=="all":
                for m,j in v.items():
                    print("FOCUS",tag+"_all_"+m,encode(j).decode())
            else:
                print("FOCUS",tag+"_"+k,encode(v).decode())
    for k in ("input","prediction","settlement","rule_commit","run","daily"):
        print("FOCUS",k,encode(summary[k]).decode())
    (out/"focus.json").write_bytes(encode(summary))
    print("FOCUS complete true")
