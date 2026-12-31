"""Reuse and verify the turn ledger. Keep pre-race records independent of diagnosis."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json
import os

from x20_turn_input import inputs,coverage
from x20_turn_study import freeze
from x20_scene_source import FIRST,LAST,digest,encode,pins
from x20_turn_model import method,E

BASE_FILE = "research/results/x20_turn_20261231.json"
OUT = Path("order-report")

def write_gz(path,x):
    path.write_bytes(gzip.compress(encode(x),compresslevel=5,mtime=0))

def log(k,v):
    print("ORDER",k,encode(v).decode(),flush=True)

def load():
    data = inputs()
    baseline = json.loads(Path(BASE_FILE).read_text())
    supply = coverage(data)
    assert supply == baseline["supply"]
    archive = {d:t for d,t in data.items() if d<=LAST}
    assert digest(archive)==baseline["source"]
    cache = Path("order-base")
    cache.mkdir(exist_ok=True)
    path = cache/(baseline["ledger"]+".gz")
    if path.exists() and len(archive)==len(data):
        locked = json.loads(gzip.decompress(path.read_bytes()))
        truth = {d:{k:t for k,(_,t) in day.items()} for d,day in data.items()}
        audit = baseline["audit"]
    else:
        locked,truth,audit = freeze(data)
    initial = {d:v for d,v in locked.items() if d<=LAST}
    assert digest(initial)==baseline["ledger"]
    for d,v in locked.items():
        assert digest(v)==audit[d]["ledger"]
        assert digest(truth[d])==audit[d]["truth"]
        assert digest({k:x for k,(x,_) in data[d].items()})==audit[d]["before"]
    if not path.exists():
        write_gz(path,initial)
    # Match the ordering of JSON cache hits on fresh runs, too.
    for day in locked.values():
        for p in day.values():
            p["probabilities"] = dict(sorted(p["probabilities"].items()))
    return data,locked,truth,audit

def pattern(w,tri,pairs):
    """Mutually exclusive basket attribution, plus overlap flags for inspection."""
    a,b,c = w
    any_set = any(set(z)==set(w) for z in tri)
    first2 = any(z[:2]==a+b for z in tri)
    rev = b+a+c in tri
    same_1_rev23 = a+c+b in tri
    reverse2 = any(z[:2]==b+a for z in tri)
    head = any(z[0]==a for z in tri)
    if w in tri:
        tag = "hit"
    elif first2:
        tag = "third"
    elif rev:
        tag = "swap12"
    elif same_1_rev23:
        tag = "swap23"
    elif any_set:
        tag = "other_order"
    elif reverse2:
        tag = "reverse_and_third"
    elif head:
        tag = "first_only"
    else:
        tag = "no_first"
    return dict(label=tag,exact=a+b in pairs,set3=any_set,prefix=first2,head=head,
                rev12=rev,rev23=same_1_rev23,reverse=reverse2,exact_rev=b+a in pairs)

def faults(g):
    out = Counter(n=len(g))
    for r in g:
        p = r["check"]
        out[p["label"]] += 1
        out.update({k:int(v) for k,v in p.items() if k!="label"})
        if p["label"]=="hit":
            out["both"] += p["exact"]
        else:
            out["only_two"] += p["exact"]
            out["set_miss"] += p["set3"]
            out["set_prefix_miss"] += p["set3"] and p["prefix"]
            out["swap12_any"] += p["rev12"]
            out["swap23_any"] += p["rev23"]
            out["reverse_no_prefix"] += p["reverse"] and not p["prefix"]
            out["no_head_any"] += not p["head"]
            out["miss_with_exact_prefix"] += p["exact"] and p["prefix"]
            out["miss_with_exact_not_prefix"] += p["exact"] and not p["prefix"]
    assert sum(out[k] for k in ("hit","third","swap12","swap23","other_order",
                                    "reverse_and_third","first_only","no_first"))==len(g)
    assert out["hit"]+out["third"]==out["prefix"]
    return dict(out)

def by(rows,fn,aggregate):
    groups = defaultdict(list)
    for r in rows:
        groups[str(fn(r))].append(r)
    return {k:aggregate(g) for k,g in sorted(groups.items())}

def audit_rows(locked,truth):
    g = []
    for d,day in sorted(locked.items()):
        if d>LAST:
            continue
        for k,p in sorted(day.items()):
            y = truth[d][k]
            if not y.get("w"):
                continue
            w = y["w"]
            a = p["counter"]
            g.append(dict(day=d,venue=k[:2],check=pattern(w,*p["turn"]),group=p["group"],
                          market=p["market"],card=p["card"],style=method(y["style"]),
                          input="".join(str(int(p[f])) for f in ("market","card","ex")),
                          band="low" if y["pay"]<3000 else "mid" if y["pay"]<10000 else "high",
                          branch="escape" if w[0]==p["line"][0] and method(y["style"])==E else
                          "counter" if a["boat"]==w[0] and a["move"]==method(y["style"]) else "miss"))
    return g

def diagnose(locked,truth):
    g = audit_rows(locked,truth)
    a = faults(g)
    assert (a["n"],a["exact"],a["hit"])==(3540,2335,1652)
    info = {"all":a}
    for key in ("group","style","input","band","branch"):
        info[key] = by(g,lambda r:r[key],faults)
    return info

if __name__=="__main__":
    data,locked,truth,audit = load()
    OUT.mkdir(exist_ok=True)
    result = diagnose(locked,truth)
    for k,v in result.items():
        for item,content in v.items() if k!="all" else [("all",v)]:
            log("diagnosis."+k+("."+item if k!="all" else ""),content)
    (OUT/"diagnosis.json").write_bytes(encode(result))
    print("REP complete true")
