"""Same-race settlement and post hoc diagnostics only after the ledger was written."""
from collections import Counter,defaultdict
from pathlib import Path
import os
from x20_runner_source import source,status,check,flip,OUT,write_gz,by,part,publish
from x20_runner_rules import choose,RULES
from x20_runner_model import FEATURES,freeze,key
from x20_order_study import compact
from x20_order_check import stress
from x20_scene_source import digest,encode,LAST
from x20_scene_focus import details
from x20_replay_cash import settle
from x20_turn_model import method

BASE = "ff3a0a91f8239d3d98ae709a0be5bbb22d5e1104992bbdfa80185b52854b0daf"

def lock(inputs,truth):
    old = digest({d:{k:r["base"] for k,r in day.items()} for d,day in inputs.items() if d<=LAST})
    assert old==BASE
    f,a,w = freeze(inputs,truth,choose)
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"pair-predictions.json.gz",f)
    write_gz(OUT/"coefficients.json.gz",dict(names=FEATURES,weights=w))
    return f,a

def event(d,k,r,p,y):
    w = y["w"]
    e = dict(y,day=d,v=k[:2])
    orig = r["base"]
    a = settle(e,orig)
    assert a[2]==800
    plans = {}
    flags = {}
    for name,tickets in p["picks"].items():
        check(tickets)
        b = settle(e,tickets)
        plans[name] = (800,a[4],a[5],b[4],b[5],set(orig)!=set(tickets))
        flags[name] = status(tickets,w)
    mode = r["s"]["rule"]
    return dict(day=d,key=k,venue=k[:2],plans=plans,flags=flags,w=w,mode=mode,
                head=w[0]==r["p"]["line"][0],ex=r["p"]["ex"],book=r["p"]["market"],
                input="".join(str(int(r["p"][m])) for m in ("market","card","ex")),
                prior=p["prior"][w],prob=p["prob"][w],style=method(y["style"]),
                group=r["p"]["group"],period="early" if d<="2026-12-19" else "late",
                band="low" if y["pay"]<3000 else "mid" if y["pay"]<10000 else "high",
                refund=bool(y["refund"]))

def collect(inputs,f,truth):
    rows = defaultdict(list)
    coverage = defaultdict(Counter)
    for d,day in sorted(f.items()):
        section = part(d)
        c = coverage[section]
        for k,y in sorted(truth[d].items()):
            c["scheduled"] += 1
            if k not in day:
                c["no_input"] += 1
                continue
            r = inputs[d][k]
            c["T"+str(r["p"]["m"])] += 1
            if "w" not in y:
                c["no_result"] += 1
                continue
            c["scored"] += 1
            rows[section].append(event(d,k,r,day[k],y))
    for name,g in rows.items():
        assert len(g)+coverage[name]["no_input"]+coverage[name]["no_result"]==coverage[name]["scheduled"]
    return rows,coverage

def accuracy(g):
    def one(field):
        return dict(correct=sum(r[field]>.5 for r in g),ties=sum(r[field]==.5 for r in g),
                    brier=round(sum((1-r[field])**2 for r in g)/len(g),6))
    return dict(n=len(g),before=one("prior"),after=one("prob"))

def diagnostics(g,m):
    a = details(g,m)
    a["sensitivity"] = stress(g,m)
    a["status"] = Counter(r["flags"][m] for r in g)
    a["flipped_hits"] = sum(r["flags"]["base"]=="flipped" and r["plans"][m][3]>0 for r in g)
    a["new_flips"] = sum(r["flags"][m]=="flipped" and r["flags"]["base"]!="flipped" for r in g)
    a["lost_pairs"] = sum(r["flags"][m]=="absent" and r["flags"]["base"] in ("both","right") for r in g)
    return a

def report(g):
    out = {m:diagnostics(g,m) for m in RULES}
    for field in ("mode","period","band","book","style","head","group"):
        out["by_"+field] = by(g,lambda r:r[field],lambda sub:{m:compact(sub,m) for m in RULES if m!="base"})
    out["accuracy"] = accuracy(g)
    out["accuracy_period"] = by(g,lambda r:r["period"],accuracy)
    out["accuracy_book"] = by(g,lambda r:r["book"],accuracy)
    out["non_refunds"] = {m:compact([r for r in g if not r["refund"]],m) for m in RULES}
    return out

def main():
    inputs,truth,source_audit = source()
    f,a = lock(inputs,truth)
    rows,c = collect(inputs,f,truth)
    out = dict(revision=os.environ.get("GITHUB_SHA"),parent=BASE,ledger=digest(f),coverage=c,audit=a)
    for d,b in a.items():
        b.update(before=source_audit[d]["before"],truth=source_audit[d]["truth"])
    for name,g in rows.items():
        out[name] = report(g)
    base = out["archive"]["base"]
    assert base["status"]["flipped"]==238 and base["alt"]["hits"]==1657 and base["alt"]["net"]==-664180
    assert out["archive"]["invert"]["won"]==238 and out["archive"]["invert"]["lost"]==510
    write_gz(OUT/"scored.json.gz",rows)
    (OUT/"results.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    main()
