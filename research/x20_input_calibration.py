"""Research only: repair fallback-only order probabilities from past venue results."""
from collections import Counter, defaultdict
from datetime import datetime
from math import sqrt
from pathlib import Path
import gzip
import json
import os

from x20_input_audit import FALLBACK, racing_strength, evaluate
from x20_scene_source import FIRST, LAST, digest, encode, stage
from x20_scene_rules import ORDERS, History, predict, blend
from x20_scene_focus import ranks, details, groups
from x20_scene_study import pct, brief

PAIR = sorted(set(t[:2] for t in ORDERS))
NAMES = ("head", "pair", "local", "signal", "available")


class Profile:
    def __init__(self):
        self.pairs = defaultdict(Counter)
        self.players = History()

    def learn(self,d,k,y):
        if "w" in y and not y.get("refund"):
            for v in (k[:2],"*"):
                self.pairs[v][y["w"][:2]] += 1
            self.players.learn(d,k[:2],y)

    def prior(self,venue):
        a, b = self.pairs["*"], self.pairs[venue]
        n, m = sum(a.values()), sum(b.values())
        return {p:(b[p]+60*(a[p]+1)/(n+30))/(m+60) for p in PAIR}


def transport(x,prior,depth):
    # Set a marginal distribution and preserve the within-prefix odds ratios.
    target, actual, n = Counter(),Counter(),Counter()
    for t,v in prior.items():
        target[t[:depth]] += v
    for t,v in x.items():
        actual[t[:depth]] += v
        n[t[:depth]] += 1
    def value(t):
        p = t[:depth]
        return target[p] * (x[t]/actual[p] if actual[p] else 1/n[p])
    return {t:value(t) for t in ORDERS}


def lock_one(d,k,a,frozen,profile):
    meta = frozen["meta"]
    ref, ref2 = frozen["plans"]["marketT"][0], frozen["plans"]["marketE"][0]
    p = dict(zip(ORDERS,a["prob"],strict=True))
    active = meta["mode"]==FALLBACK
    models = dict.fromkeys(NAMES,p)
    scene = "unchanged"
    picks = []
    if active:
        prior = profile.prior(k[:2])
        models["head"] = transport(p,prior,1)
        models["pair"] = transport(p,prior,2)
        card = racing_strength(a)
        market = {t:1/a["book"][t] for t in ORDERS} if a["book"] else None
        anchor = card or market or models["pair"]
        models["available"] = anchor
        models["local"] = {t:sqrt(anchor[t]*models["pair"][t]) for t in ORDERS}
        models["signal"] = models["local"]
        old = predict(d,k[:2],a,profile.players,require_weather=True)
        scene = old["rule"]
        if scene in ("tilt6", "st_attack"):
            picks = old["plans"][scene][1]
    q = {}
    calibration = {}
    for method,weights in models.items():
        r3, r2 = ranks(weights)
        assert active or (r3[:8] == ref and r2[:5] == ref2)
        tickets = r3[:8]
        if method=="signal" and picks:
            tickets = blend(tickets,[t for t in r3 if t in picks],2)
        q[method+"T"] = (ref,tickets)
        if method!="signal":
            q[method+"E"] = (ref2,r2[:5])
        calibration[method] = sum(v for t,v in weights.items() if t[0]=="1")/sum(weights.values())
    return dict(meta=meta,scene=scene,plans=q,prob=calibration)


def lock(data,frozen):
    profile = Profile()
    later = []
    locked = {}
    for d, day in sorted(data.items()):
        start = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        pending = []
        for prev, k, y in later:
            if prev < d and y["known"] < start:
                profile.learn(prev,k,y)
            else:
                pending.append((prev,k,y))
        later = pending
        if d>=FIRST:
            locked[d] = {k:lock_one(d,k,day[k][0],p,profile) for k,p in frozen[d].items()}
        for k,(_,y) in day.items():
            if y.get("known"):
                later.append((d,k,y))
    return locked


def audit(g):
    active = [r for r in g if r["meta"]["mode"]==FALLBACK]
    n = len(active)
    names = [k+m for k in NAMES for m in ("E","T") if k!="signal" or m!="E"]
    report = dict(overall={k:details(g,k) for k in names},changed={k:brief(active,k) for k in names},
                  predicted1={m:pct(sum(r["prob"][m] for r in active),n) for m in NAMES},
                  actual1=pct(sum(r["w"][0]=="1" for r in active),n),n=n,
                  by_day={m:groups(active,lambda r:r["day"],m) for m in names},
                  venue={m:groups(active,lambda r:r["venue"],m) for m in ("localT","availableT","signalT","localE")},
                  signal={m:groups(active,lambda r:r["scene"],m) for m in ("localT","signalT")})
    for k in names:
        a = report["overall"][k]
        assert a["gain"] == sum(x[6] for x in report["by_day"][k].values())
        assert a["ref"]["hits"]+a["won"]-a["lost"]==a["alt"]["hits"]
        assert a["n"]==len(g) and a["changed"]<=n
    return report


def main():
    root = Path("input-report")
    data = stage()
    prior = json.loads((root/"audit.json").read_bytes())
    frozen = json.loads(gzip.decompress((root/"plans.gz").read_bytes()))
    assert digest(frozen) == prior["prediction"]
    locked = lock(data,frozen)
    (root/"calibration-plans.gz").write_bytes(gzip.compress(encode(locked),mtime=0))
    results = evaluate(locked,data)
    summary = dict(input=prior["input_sha"],original=prior["prediction"],ledger=digest(locked),
                   settlement=prior["settlement"],run=os.getenv("GITHUB_RUN_ID"),
                   program=os.getenv("GITHUB_SHA"),virtual_only=True)
    for name,cond in [("archive",lambda d:d<=LAST),("transition",lambda d:d=="2026-12-31"),
                      ("forward",lambda d:d>"2026-12-31")]:
        if name not in prior:
            continue
        rows = [e for e in results if cond(e["day"])]
        current = audit(rows)
        assert len(rows)==prior[name]["coverage"][2]
        for k,meta in current["overall"].items():
            assert meta["ref"] == prior[name]["all"]["mixed"+k[-1]]["ref"]
        summary[name] = current
        for k,v in current.items():
            if k=="overall":
                for m,x in v.items():
                    print("CAL",name+"_all_"+m,encode(x).decode())
            else:
                print("CAL",name+"_"+k,encode(v).decode())
    print("CAL version",encode({k:v for k,v in summary.items() if isinstance(v,str)}).decode())
    (root/"calibration.json").write_bytes(encode(summary))
    print("CAL complete true")


if __name__=="__main__":
    main()
