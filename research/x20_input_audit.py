"""Read-only audit of source modes and race ordering, using the original frozen books."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from math import exp, sqrt
from pathlib import Path
import gzip
import json
import os

from x20_scene_source import FIRST, LAST, IND, stage, snapshot, pins, read, digest, encode, forecast
from x20_scene_rules import ORDERS
from x20_scene_focus import ranks, details, groups
from x20_scene_study import brief, pct
from x20_replay_cash import settle

FALLBACK = "third_place_marginal_fallback"
JST = timezone(timedelta(hours=9))
LANE = (0, 1.25, .35, .15, -.10, -.35, -.60)


def modes(data):
    root = Path("source-cache")
    root.mkdir(exist_ok=True)
    by_source = defaultdict(list)
    out = {}
    targets = {}
    for d, (_, ref) in pins().items():
        if d < FIRST:
            continue
        signature = digest({k:a for k,(a,_) in data[d].items()})
        p = root/(d+"-"+ref+"-"+signature+".json")
        targets[d] = p
        if not p.is_file():
            by_source[ref].append(d)
    for ref, days in by_source.items():
        stamps = snapshot(IND, ref, days)
        for d in days:
            meta = {}
            for k, (a, _) in data[d].items():
                if "prob" not in a:
                    continue
                cut = datetime.fromtimestamp(a["at"]+60*a["m"], JST)
                path = f"{d}/x20_predictions/{k}/{cut:%H%M}/X20_60d_venue_frozen.json"
                doc = read(IND/path)
                assert stamps.get(path) == a["x_commit"] and forecast(doc,k,cut,stamps[path]) == (a["m"],a["prob"])
                assert doc["model"] == "X20_60d_venue_frozen" and cut.date().isoformat()==d
                meta[k] = dict(mode=doc.get("g_source_mode") or "unmarked",
                               history=doc.get("g_history_status") or "unmarked",
                               ex=bool(doc.get("exhibition_fetched_at")),
                               age=round((cut-datetime.fromisoformat(doc["calculated_at"])).total_seconds()/60,1))
            targets[d].write_bytes(encode(meta))
    for d,p in targets.items():
        out[d] = read(p)
        assert out[d].keys() == {k for k,(a,_) in data[d].items() if "prob" in a}
    return out


def racing_strength(obs):
    # Fixed finishing-order prior. Uses the same course offsets as the existing independent study.
    ex, entry = obs["ex"], obs["entry"]
    if not (ex and entry):
        return None
    avg = sum(t[0] for t in ex.values())/6
    weights = {}
    for s, row in entry.items():
        _, grade, f, st, win, local, motor = row
        speed = (avg-ex[s][0])*.055
        gap = .32*(win-5)+.08*((local or win)-win)+.012*((motor or 35)-35)
        weights[s] = exp(LANE[ex[s][1]]+speed+gap+3*(.16-st)-.10*min(2,f))
    total = sum(weights.values())
    return {p:weights[p[0]]/total*weights[p[1]]/(total-weights[p[0]])*
            weights[p[2]]/(total-weights[p[0]]-weights[p[1]]) for p in ORDERS}


def plans(obs, meta):
    x = dict(zip(ORDERS,obs["prob"],strict=True))
    base, pairs = ranks(x)
    ref = {"T":base[:8],"E":pairs[:5]}
    active = meta["mode"] == FALLBACK
    book = obs["book"]
    strength = racing_strength(obs) if active else None
    market = {p:1/book[p] for p in ORDERS} if book else None
    anchor = market or strength or x
    weights = {"market":market or x,"racer":strength or x,"mixed":x,
               "third":x,"balanced":x}
    if active:
        weights["mixed"] = {p:sqrt(x[p]*anchor[p]) for p in ORDERS}
        # Restore first/second joint weights. Only borrow X20's conditional third.
        xm, am = Counter(), Counter()
        for p in ORDERS:
            xm[p[:2]] += x[p]
            am[p[:2]] += anchor[p]
        weights["third"] = {p:am[p[:2]]*x[p]/xm[p[:2]] if xm[p[:2]] else anchor[p] for p in ORDERS}
        weights["balanced"] = ({p:sqrt(strength[p]*market[p]) for p in ORDERS}
                               if market and strength else anchor)
    choices = {}
    for name, model in weights.items():
        q, t = ranks(model) if active else (base,pairs)
        choices[name+"T"] = (ref["T"],q[:8])
        choices[name+"E"] = (ref["E"],t[:5])
    return dict(meta=meta,priced=bool(book),ready=bool(strength),plans=choices,
                top1=base[0][0], third=base[0][2],
                mass1=round(sum(a for p,a in x.items() if p[0]=="1"),8),
                last1=round(sum(a for p,a in x.items() if p[2]=="1"),8))


def evaluate(locked,data):
    results = []
    for d,group in locked.items():
        for k,q in group.items():
            y = data[d][k][1]
            if "missing" in y:
                continue
            e = dict(y,day=d,v=k[:2])
            cash = {}
            for m,(base,bets) in q["plans"].items():
                a,b = settle(e,base),settle(e,bets)
                assert a[2]==b[2]
                cash[m] = (a[2],a[4],a[5],b[4],b[5],set(base)!=set(bets))
            results.append(dict(q,day=d,key=k,venue=k[:2],plans=cash,w=e["w"]))
    return results


def profile(g):
    n = len(g)
    rate = lambda f:pct(sum(f(r) for r in g),n)
    return dict(n=n,ex=sum(r["meta"]["ex"] for r in g),priced=sum(r["priced"] for r in g),
                first1=rate(lambda r:r["mass1"]),third1=rate(lambda r:r["last1"]),
                top_first1=rate(lambda r:r["top1"]=="1"),top_third1=rate(lambda r:r["third"]=="1"),
                actual1=rate(lambda r:r["w"][0]=="1"),actual3=rate(lambda r:r["w"][2]=="1"),
                T=brief(g,"mixedT"),E=brief(g,"mixedE"))


def report(rows):
    available = [r for r in rows if r["meta"]["mode"]==FALLBACK]
    def subset(f):
        z = defaultdict(list)
        for e in rows:
            z[f(e)].append(e)
        return {k:profile(g) for k,g in sorted(z.items())}
    methods = ("marketT","mixedT","thirdT","racerT","balancedT",
               "marketE","mixedE","thirdE","racerE","balancedE")
    return dict(all={m:details(rows,m) for m in methods},
                fallback={m:details(available,m) for m in methods},
                modes=subset(lambda r:r["meta"]["mode"]),
                status=subset(lambda r:r["meta"]["history"]),
                source_by_day={d:Counter(r["meta"]["mode"] for r in rows if r["day"]==d)
                               for d in sorted({e["day"] for e in rows})},
                by_quote={m:groups(available,lambda r:int(r["priced"])+2*int(r["ready"]),m) for m in methods},
                by_venue={m:groups(available,lambda r:r["venue"],m) for m in ("mixedT","balancedT","mixedE","balancedE")})


def main():
    data = stage()
    prior = read(Path("research/results/x20_scene_20261231.json"))
    for d,(i,_,s) in prior["date_hashes"].items():
        assert digest({k:a for k,(a,_) in data[d].items()})==i
        assert digest({k:y for k,(_,y) in data[d].items()})==s
    meta = modes(data)
    locked = {d:{k:plans(data[d][k][0],m) for k,m in g.items()} for d,g in meta.items()}
    out = Path("input-report")
    out.mkdir(exist_ok=True)
    (out/"plans.gz").write_bytes(gzip.compress(encode(locked),mtime=0))
    rows = evaluate(locked,data)
    summary = dict(modes_sha=digest(meta),input_sha=digest({d:{k:a for k,(a,_) in data[d].items()} for d in meta}),
                   prediction=digest(locked),settlement=digest({d:{k:y for k,(_,y) in day.items()} for d,day in data.items()}),
                   run=os.getenv("GITHUB_RUN_ID"),program=os.getenv("GITHUB_SHA"),virtual_only=True,pins=pins())
    for tag,cond in (("archive",lambda d:d<=LAST),("transition",lambda d:d=="2026-12-31"),
                     ("forward",lambda d:d>"2026-12-31")):
        ds = [d for d in meta if cond(d)]
        if not ds:
            continue
        g = [e for e in rows if cond(e["day"])]
        r = report(g)
        r["coverage"] = [sum(len(data[d]) for d in ds),sum(len(meta[d]) for d in ds),len(g)]
        if tag=="archive":
            for key in "ET":
                assert r["all"]["mixed"+key]["ref"]==prior["all"][key]["ref"]
        summary[tag] = r
        for k,v in r.items():
            if k in ("all","fallback"):
                for m,row in v.items():
                    print("AUDIT",tag+"_"+k+"_"+m,encode(row).decode())
            else:
                print("AUDIT",tag+"_"+k,encode(v).decode())
    (out/"audit.json").write_bytes(encode(summary))
    print("AUDIT version",encode({k:v for k,v in summary.items() if isinstance(v,str)}).decode())
    print("REP complete true")


if __name__ == "__main__":
    main()
