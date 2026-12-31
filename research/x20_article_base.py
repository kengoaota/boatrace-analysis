"""Article study. Re-use the exact 8-ticket runner ledger. Never expose labels to the plans."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,json,os
from x20_runner_source import source,check
from x20_runner_gate import save
from x20_runner_replay import PARENT
from x20_order_ledger import write_gz,by
from x20_order_study import publish,part
from x20_turn_model import E,S,M,Z,method
from x20_scene_source import LAST,digest,encode

BASE = Path("research/results/x20_runner_replay_20261231.json")
OUT = Path("article-report")

def load():
    inputs,truth,audit = source()
    prev = json.loads(BASE.read_text())
    for d,q in prev["audit"].items():
        assert audit[d]["before"]==q["before"] and audit[d]["truth"]==q["truth"]
    cache = Path("article-base")
    cache.mkdir(exist_ok=True)
    file = cache/(prev["ledger"]+".gz")
    if file.exists() and max(inputs)<=LAST:
        z = json.loads(gzip.decompress(file.read_bytes()))
        old,locked = z["old"],z["new"]
    else:
        old,locked,_,_ = save(inputs,truth,PARENT)
    assert digest({d:g for d,g in locked.items() if d<=LAST})==prev["ledger"]
    assert digest({d:g for d,g in old.items() if d<=LAST})==prev["parent"]
    if not file.exists() and max(inputs)<=LAST:
        write_gz(file,dict(old=old,new=locked))
    for d,day in inputs.items():
        assert set(locked[d])==set(day)
        for k,x in day.items():
            x["ref"] = locked[d][k]["picks"]["inside"]
            x["dist"] = old[d][k]["total"]
            check(x["ref"])
            assert all(score>0 for score in x["dist"].values())
    return inputs,truth,audit

def actual(g):
    # Retrospective, official finishing method and *actual* entry. Never used for prediction.
    return [len(g),sum(r["in2"] for r in g),sum(r["out2"] for r in g),
            sum(r["out3"] for r in g),sum(r["in3"] for r in g),
            sum(r["in2"] and r["out3"] or r["in3"] and r["out2"] for r in g)]

def summarize(inputs,truth):
    raw,excluded,valid = [],Counter(),[]
    for d,day in sorted(inputs.items()):
        if d>LAST:
            continue
        for k,r in day.items():
            y = truth[d][k]
            if not y.get("w"):
                excluded["unscored"]+=1
                continue
            racers = y["racers"]
            if y["refund"]:
                excluded["refund"]+=1
                continue
            if not racers:
                excluded["no_line"]+=1
                continue
            a,b,c = y["w"]
            start = "".join(sorted(racers,key=lambda t:racers[t][1]))
            course = start.index(a)+1
            s = method(y["style"])
            raw.append(dict(style=s,first=course))
            if course not in (2,3,4,5):
                continue
            inside,outside = start[0],start[course]
            valid.append(dict(d=d,v=k[:2],period="early" if d<="2026-12-19" else "late",
                              style=s,first=course,boat=a,outer=outside,in2=b==inside,in3=c==inside,
                              out2=b==outside,out3=c==outside,straight=start=="123456",
                              same=r["p"]["ex"] and r["p"]["line"]==start))
    assert len(raw)+excluded["refund"]+excluded["no_line"]==3540
    out = dict(excluded=excluded,lines=len(raw),eligible=len(valid),
               by_course=by(valid,lambda z:z["first"],lambda h:by(h,lambda z:z["style"],actual)),
               all=by(valid,lambda z:z["style"],actual),
               period=by(valid,lambda z:z["period"],lambda h:by(h,lambda z:z["style"],actual)),
               same=by([z for z in valid if z["same"]],lambda z:z["style"],actual),
               straight=by([z for z in valid if z["straight"]],lambda z:z["style"],actual),
               matched=by([z for z in valid if z["first"] in (3,4,5)],lambda z:z["style"],actual),
               actual4=by([z for z in valid if z["first"]==4 and z["boat"]=="4" and z["outer"]=="5"],
                          lambda z:z["style"],actual),
               venue=by(valid,lambda z:z["v"],lambda h:by(h,lambda z:z["style"],actual)))
    return out

if __name__=="__main__":
    inputs,truth,audit = load()
    ref = digest({d:{k:r["ref"] for k,r in day.items()} for d,day in inputs.items() if d<=LAST})
    report = dict(archive=summarize(inputs,truth),reference=ref,revision=os.environ.get("GITHUB_SHA"))
    OUT.mkdir(exist_ok=True)
    (OUT/"flows.json").write_bytes(encode(report))
    publish(report)
    print("REP complete true")
