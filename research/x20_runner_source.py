"""Pair order audit on the locked pre-race turn and order forecasts. No site writes."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json
import os

from x20_order_ledger import load,write_gz,by
from x20_order_rules import predict_days
from x20_order_context import adjust
from x20_order_study import part,publish
from x20_scene_source import FIRST,LAST,digest,encode
from x20_scene_rules import ORDERS
from x20_replay_cash import settle
from x20_turn_model import method

OUT = Path("runner-report")
PARENT = Path("research/results/x20_order_context_20261231.json")
KEYS = ("both","right","flipped","absent")

def flip(t):
    return t[0]+t[2]+t[1]

def status(tickets,w):
    if w in tickets:
        return "both" if flip(w) in tickets else "right"
    return "flipped" if flip(w) in tickets else "absent"

def check(x):
    assert len(set(x))==len(x)==8 and all(z in ORDERS for z in x)

def source():
    data,locked,truth,audit = load()
    previous = json.loads(PARENT.read_text())
    archive = {d:q for d,q in data.items() if d<=LAST}
    assert digest(archive)==previous["source"]
    for d,u in previous["audit"].items():
        assert all(audit[d][k]==u[k] for k in ("before","truth"))
    folder = Path("runner-base")
    folder.mkdir(exist_ok=True)
    tag = digest([Path("research/"+fn+".py").read_text() for fn in
                 ("x20_order_choice","x20_order_context","x20_order_rules","x20_order_ledger","x20_runner_source")])
    file = folder/(previous["ledger"]+"-"+tag+".gz")
    if file.is_file() and not any(d>LAST for d in locked):
        cached = json.loads(gzip.decompress(file.read_bytes()))
        assert digest(cached["dist"])==cached["digest"]
        ledger,dist = cached["ledger"],cached["dist"]
    else:
        pairs = {}
        raw,_,_ = predict_days(data,locked,truth,pairs)
        assert digest({d:g for d,g in raw.items() if d<=LAST})==previous["parent"]
        ledger,_ = adjust(locked,raw,pairs,truth)
        dist = {d:{k:pairs[d,k] for k in day} for d,day in ledger.items()}
    assert digest({d:g for d,g in ledger.items() if d<=LAST})==previous["ledger"]
    if not file.exists() and not any(d>LAST for d in locked):
        write_gz(file,dict(dist=dist,ledger=ledger,digest=digest(dist)))
    inputs = {}
    for d,day in sorted(ledger.items()):
        inputs[d] = {}
        assert set(day)==set(locked[d])
        if d<=LAST:
            assert digest(day)==previous["audit"][d]["ledger"]
        for k,s in sorted(day.items()):
            p = locked[d][k]
            x = data[d][k][0]
            assert x["m"] in (5,8) and x["at"]==x["cut"]-60*x["m"]
            assert all(0<max(t)<=x["at"] for t in x["provenance"].values())
            base = s["picks"]["segment"]
            check(base)
            a,b = dist[d][k]
            assert set(a)==set(b)==set(ORDERS)
            inputs[d][k] = dict(x=x,p=p,s=s,base=base,plain=a,move=b)
    return inputs,truth,audit

def lane_scores(rec):
    x,p = rec["x"],rec["p"]
    return dict(zip(p["line"],p["start"])),dict(zip(p["line"],p["time"]))

def overview(g):
    res = Counter(n=len(g))
    for r in g:
        now,old = r["now"],r["old"]
        res[now] += 1
        res["old_"+old] += 1
        res["pairs"] += r["pairs"]
        res["old_pairs"] += r["old_pairs"]
        res["equal"] += r["same"]
        res["nohead"] += not r["head"]
        res["refund"] += bool(r["refund"])
        res["rank_gain"] += r["revpay"] if now=="flipped" else 0
        res["rank_loss"] += r["revpay"] if now=="right" else 0
    res["only_one"] = res["flipped"]+res["right"]
    return res

def diag(inputs,truth):
    g = []
    for d,day in sorted(inputs.items()):
        if d>LAST:
            continue
        for k,r in day.items():
            y = truth[d][k]
            if not y.get("w"):
                continue
            w = y["w"]
            base,old = r["base"],r["p"]["turn"][0]
            x,p,s = r["x"],r["p"],r["s"]
            now = status(base,w)
            row = dict(day=d,venue=k[:2],w=w,now=now,old=status(old,w),style=method(y["style"]),
                       period="early" if d<="2026-12-19" else "late",
                       mode=s["rule"],bucket=p["group"],inside=w[0]==p["line"][0],
                       market=bool(x["book"]),refund=bool(y["refund"]),same=set(base)==set(old),
                       head=w[0] in [t[0] for t in base],
                       pairs=sum(flip(t) in base for t in base)//2,old_pairs=sum(flip(t) in old for t in old)//2,
                       band="low" if y["pay"]<3000 else "mid" if y["pay"]<10000 else "high",
                       gross=settle(dict(y,day=d,v=k[:2]),base)[3],revpay=y["pay"])
            if now in ("flipped","right"):
                z = w if now=="right" else flip(w)
                row.update(slot=base.index(z)+1,inside_second=p["line"][0]==z[1],
                           plain=r["plain"][flip(z)]>r["plain"][z],
                           move=r["move"][flip(z)]>r["move"][z],
                           market_flip="missing" if not x["book"] else x["book"][flip(z)]<x["book"][z],
                           exact="both" if z[:2] in s["picks"]["segment2"] and flip(z)[:2] in s["picks"]["segment2"]
                           else "current" if z[:2] in s["picks"]["segment2"] else "flip" if
                           flip(z)[:2] in s["picks"]["segment2"] else "none")
            g.append(row)
    a = overview(g)
    assert a["n"]==3540 and a["flipped"]==238 and a["old_flipped"]==176
    assert a["right"]+a["both"]==1657 and a["old_right"]+a["old_both"]==1652
    assert sum(r["gross"] for r in g)==2167820
    res = dict(all=a,transitions=by(g,lambda r:r["old"],lambda v:Counter(r["now"] for r in v)))
    for f in ("mode","style","bucket","band","period","market","inside","venue"):
        res[f] = by(g,lambda r:r[f],overview)
    only = [r for r in g if r["now"] in ("right","flipped")]
    for f in ("slot","plain","move","market_flip","exact","inside_second"):
        res["single_"+f] = by(only,lambda r:r[f],lambda rows:Counter(r["now"] for r in rows))
    return res

if __name__=="__main__":
    inputs,truth,audit = source()
    OUT.mkdir(exist_ok=True)
    out = dict(revision=os.environ.get("GITHUB_SHA"),archive=diag(inputs,truth),
               baseline=digest({d:{k:r["base"] for k,r in day.items()} for d,day in inputs.items() if d<=LAST}))
    (OUT/"diagnosis.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")
