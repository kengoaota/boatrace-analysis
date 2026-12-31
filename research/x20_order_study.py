"""Paired retrospective comparison. Archive, transition date and forward dates never pool."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json
import os
from x20_scene_source import FIRST,LAST,encode,digest,pins
from x20_scene_focus import details
from x20_scene_study import brief,pct,stats
from x20_replay_cash import settle
from x20_order_ledger import load,diagnose,pattern,faults,by,write_gz,log,OUT
from x20_order_choice import CORE,MOVE
from x20_order_rules import TRI,PAIR,WIN,predict_days
from x20_turn_model import E,method

def score(d,k,p,y):
    e = dict(y,day=d,v=k[:2])
    w = y["w"]
    t = p["picks"]
    plans = {}
    checks = {}
    first = {}
    for lab,tickets in t.items():
        base = t["base2" if lab in PAIR else "base"]
        a,b = settle(e,base),settle(e,tickets)
        assert a[2]==b[2] and a[2] in (500,800)
        plans[lab] = (a[2],a[4],a[5],b[4],b[5],set(base)!=set(tickets))
        if lab in TRI:
            checks[lab] = pattern(w,tickets,t["base2"])
            first[lab] = len({z[0] for z in tickets})
    move = method(y["style"])
    branch = "escape" if w[0]==p["inside"] and move==E else "counter" if w[0]+move==p["counter"] else "other"
    group = p["group"]
    return dict(day=d,key=k,venue=k[:2],group=group,branch=branch,action=p["action"],win=w,
                band="low" if y["pay"]<3000 else "mid" if y["pay"]<10000 else "high",
                windup="early" if d<="2026-12-19" else "late",style=move,refund=bool(y["refund"]),
                input="".join(str(int(p[f])) for f in ("market","entry","ex")),book=p["market"],
                plans=plans,checks=checks,first=first,check=checks["base"])

def stage(g,m):
    return [sum(e["checks"][m][f] for e in g) for f in ("head","prefix","set3")]+[
            sum(e["plans"][m][3]>0 for e in g),round(sum(e["first"][m] for e in g)/len(g),3)]

def transitions(g,m):
    gains = Counter()
    losses = Counter()
    for r in g:
        _,a,_,b,_,_ = r["plans"][m]
        if b and not a:
            gains[r["checks"]["base"]["label"]] += 1
        if a and not b:
            losses[r["checks"][m]["label"]] += 1
    return [gains,losses]

def compact(g,m):
    a = stats(g,m)
    return [a["n"],a["changed"],a["ref"]["hits"],a["alt"]["hits"],a["ref"]["roi"],a["alt"]["roi"],
            a["gain"],a["won"],a["lost"]]

def paired(g,base,alt):
    rows = []
    for r in g:
        a,b = r["plans"][base],r["plans"][alt]
        rows.append(dict(day=r["day"],venue=r["venue"],
                         plans={"x":(a[0],a[3],a[4],b[3],b[4],r["sets"][base]!=r["sets"][alt])}))
    return details(rows,"x")

def summary(g):
    out = {}
    out["totals"] = dict(n=len(g),refunds=sum(r["refund"] for r in g),days=len({r["day"] for r in g}),
                         venues=len({r["venue"] for r in g}))
    for m in TRI+PAIR:
        a = details(g,m)
        if m in TRI:
            a["stage"] = stage(g,m)
            a["changes"] = transitions(g,m)
            a["stage_group"] = by(g,lambda r:r["group"],lambda z:stage(z,m))
        out[m] = a
    for key in ("group","band","branch","windup","book","style","input"):
        out["split_"+key] = by(g,lambda r:r[key],lambda z:{m:compact(z,m) for m in TRI+PAIR if m not in ("base","base2")})
    for m in ("move","move2","switch","third","price"):
        out["venue_"+m] = by(g,lambda r:r["venue"],lambda z:compact(z,m))
    out["actions"] = by(g,lambda r:r["action"],lambda z:compact(z,"switch"))
    out["miss"] = faults(g)
    for a,b in (("plain","move"),("plain2","move2"),("move","price"),("move","switch")):
        out[a+"_to_"+b] = paired(g,a,b)
    return out

def part(d):
    return "archive" if d<=LAST else "transition" if d<"2027-01-01" else "forward"

def publish(out):
    # Small log records allow verification against the aggregate's SHA-256.
    for k,v in out.items():
        if k in ("archive","transition","forward","audit","pins"):
            for name,item in v.items():
                if len(encode(item))>4800 and isinstance(item,dict):
                    for sub,u in item.items():
                        log(k+"."+name+"."+sub,u)
                else:
                    log(k+"."+name,item)
        else:
            log(k,v)
    print("ORDER_SHA",digest(out))

def run():
    data,locked,truth,base_audit = load()
    f,audit,coeff = predict_days(data,locked,truth)
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"forecasts.json.gz",f)
    write_gz(OUT/"weights.json.gz",dict(names=CORE+MOVE,values=coeff))
    for d in audit:
        audit[d].update(before=base_audit[d]["before"],truth=base_audit[d]["truth"],
                        reference=base_audit[d]["ledger"])
        assert audit[d]["history"]==base_audit[d]["n"]
        assert set(f[d])==set(locked[d])
    rows,coverage = defaultdict(list),defaultdict(Counter)
    for d,day in sorted(f.items()):
        name = part(d)
        c = coverage[name]
        for k,y in truth[d].items():
            c["scheduled"] += 1
            if k not in day:
                c["missing_input"] += 1
                continue
            p = day[k]
            c["T"+str(p["m"])] += 1
            if not y.get("w"):
                c["no_result"] += 1
                continue
            c["scored"] += 1
            row = score(d,k,p,y)
            row["sets"] = {m:sorted(q) for m,q in p["picks"].items()}
            rows[name].append(row)
    out = dict(audit=audit,pins=pins(),revision=os.environ.get("GITHUB_SHA"),coverage=coverage,
               ledger=digest(f),source=digest(data),reference=digest(locked),coefficient_hash=digest(coeff))
    for name,g in rows.items():
        assert len(g)+coverage[name]["missing_input"]+coverage[name]["no_result"]==coverage[name]["scheduled"]
        out[name] = summary(g)
    a = out["archive"]
    assert a["miss"]==diagnose(locked,truth)["all"]
    assert a["base"]["alt"]["net"]==-754480 and a["base2"]["alt"]["net"]==-401850
    assert a["base"]["stage"][:2]==a["third"]["stage"][:2]
    assert all(set(t["picks"])==set(TRI+PAIR) for day in f.values() for t in day.values())
    write_gz(OUT/"scores.json.gz",rows)
    (OUT/"results.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
