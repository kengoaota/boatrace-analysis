"""Check fixed-cost alternatives and predicted scenarios separately on identical slates."""
from collections import Counter,defaultdict
import os
from x20_order_ledger import load,write_gz,by,OUT,pattern
from x20_order_rules import predict_days
from x20_order_study import part,score,compact,stage,transitions,paired,publish
from x20_order_context import adjust
from x20_scene_source import LAST,digest,encode
from x20_scene_focus import details
from x20_replay_cash import settle
from x20_turn_model import method,E
import x20_order_balance as balance

ORIGINAL = "a45f0ccdacd8e110b37bb5aa960f967e822c70daa84dae0601b4a09d9100e6ba"
ALTS = ("segment","calibrated","core","segment2")

def verify(d,k,p,primary,study,y):
    row = score(d,k,primary,y)
    old = primary["picks"]
    row["sets"] = {m:sorted(t) for m,t in {**old,**study["picks"]}.items()}
    w = y["w"]
    action = w[0]+method(y["style"])
    origin = primary["counter"]
    row.update(rule=study["rule"],calrule=study["calrule"],old=p["escape"],new=study["escape"],
               calgroup=study["group"],target=action==p["line"][0]+E,
               other=method(y["style"])!=E,orig=action==origin,alt=action==study["attack"],
               switched=origin!=study["attack"],old_head=w[0]==origin[0],new_head=w[0]==study["attack"][0],
               known=bool(y["style"]))
    e = dict(y,v=k[:2],day=d)
    for m,t in study["picks"].items():
        base = old["base2" if m=="segment2" else "base"]
        a,b = settle(e,base),settle(e,t)
        assert a[2]==b[2]
        row["plans"][m] = (a[2],a[4],a[5],b[4],b[5],set(base)!=set(t))
        if m!="segment2":
            row["checks"][m] = pattern(w,t,study["picks"]["segment2"])
            row["first"][m] = len(set(z[0] for z in t))
    return row

def reliability(g):
    g = [r for r in g if r["known"]]
    def count(rows):
        return [len(rows),sum(r["target"] for r in rows),sum(r["orig"] for r in rows),
                sum(r["alt"] for r in rows),round(sum(r["old"] for r in rows),5),
                round(sum(r["new"] for r in rows),5)]
    def scale(key):
        if not g:
            return {}
        return dict(mean=round(sum(r[key] for r in g)/len(g),6),
                    brier=round(sum((r[key]-r["target"])**2 for r in g)/len(g),6),
                    correct=sum((r[key]>=.50)==r["target"] for r in g))
    failed = [r for r in g if r["other"]]
    return dict(n=len(g),actual=sum(r["target"] for r in g),before=scale("old"),after=scale("new"),
                classified=by(g,lambda r:r["group"],count),adjusted=by(g,lambda r:r["calgroup"],count),
                alternate=count(failed),head=[sum(r[k] for r in failed) for k in ("old_head","new_head")],
                changed=count([r for r in g if r["switched"]]),
                relabeled=sum(r["group"]!=r["calgroup"] for r in g))

def stress(g,m):
    plus,totals = defaultdict(Counter),defaultdict(Counter)
    diff = []
    for r in g:
        cost,p,rf,q,rr,_ = r["plans"][m]
        change = q+rr-p-rf
        diff.append(change)
        for f in ("day","venue"):
            plus[f][r[f]] += change
            totals[f][r[f]] += q+rr-cost
    best = {k:v.most_common(1)[0] for k,v in plus.items()}
    return dict(max_gain=best,without_best={k:sum(diff)-val[1] for k,val in best.items()},
                positive={k:sum(x>0 for x in v.values()) for k,v in plus.items()},
                negative={k:sum(x<0 for x in v.values()) for k,v in plus.items()},
                net_positive={k:sum(x>0 for x in v.values()) for k,v in totals.items()},
                drop1=sum(diff)-max(diff),drop10=sum(diff)-sum(sorted(diff,reverse=True)[:10]))

def report(g):
    out = dict(read=reliability(g))
    for m in ALTS:
        a = details(g,m)
        a["sensitivity"] = stress(g,m)
        if m!="segment2":
            a["stage"] = stage(g,m)
            a["changes"] = transitions(g,m)
            for k in ("head","prefix","set3","rev12","rev23"):
                a[k] = [sum(r["checks"][z][k] and r["checks"][z]["label"]!="hit" for r in g)
                        for z in ("base",m)]
            a["from_none"] = sum(not r["checks"]["base"]["head"] and r["plans"][m][3]>0 for r in g)
            a["to_none"] = sum(not r["checks"][m]["head"] and r["plans"][m][1]>0 for r in g)
        out[m] = a
    for field in ("group","calgroup","rule","book","windup","band","style","branch","input"):
        out["split_"+field] = by(g,lambda r:r[field],lambda z:{m:compact(z,m) for m in ALTS})
    for field in ("venue","day"):
        for m in ("segment","segment2"):
            out[field+"_"+m] = by(g,lambda r:r[field],lambda z:compact(z,m))
    out["read_book"] = by(g,lambda r:r["book"],reliability)
    out["read_time"] = by(g,lambda r:r["windup"],reliability)
    out["read_venue"] = by(g,lambda r:r["venue"],lambda z:reliability(z)["adjusted"])
    out["segment_to_cal"] = paired(g,"segment","calibrated")
    return out

def examples(g,locked,ref,extra):
    chosen = {}
    for r in g:
        d,k = r["day"],r["key"]
        p = locked[d][k]
        _,old,_,new,_,_ = r["plans"]["segment"]
        if bool(old)==bool(new):
            continue
        mark = r["rule"]+("_plus" if new else "_minus")
        if mark not in chosen:
            chosen[mark] = dict(d=d,k=k,line=p["line"],st=p["start"],escape=p["escape"],
                attack=ref[d][k]["counter"],old=ref[d][k]["picks"]["base"],
                new=extra[d][k]["picks"]["segment"],w=r["win"],style=r["style"],pay=old+new)
    return chosen

def run():
    data,locked,truth,base_audit = load()
    dist = {}
    raw,audit,weights = predict_days(data,locked,truth,dist)
    assert digest({k:v for k,v in raw.items() if k<=LAST})==ORIGINAL
    ledger,aux = adjust(locked,raw,dist,truth)
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"base-forecasts.json.gz",raw)
    write_gz(OUT/"context-forecasts.json.gz",ledger)
    write_gz(OUT/"fit.json.gz",weights)
    guards,offers = balance.before(data,locked,ledger)
    for d,v in aux.items():
        assert set(ledger[d])==set(locked[d])
        v.update(before=base_audit[d]["before"],truth=base_audit[d]["truth"],parent=audit[d]["ledger"])
    rows = defaultdict(list)
    coverage = defaultdict(Counter)
    for d,day in sorted(ledger.items()):
        label = part(d)
        c = coverage[label]
        for k,y in sorted(truth[d].items()):
            c["scheduled"] += 1
            if k not in day:
                c["missing_input"] += 1
                continue
            c["T"+str(locked[d][k]["m"])] += 1
            if not y.get("w"):
                c["no_result"] += 1
                continue
            c["scored"] += 1
            rows[label].append(verify(d,k,locked[d][k],raw[d][k],day[k],y))
    out = dict(revision=os.environ.get("GITHUB_SHA"),source=digest(data),parent=digest(raw),
               ledger=digest(ledger),audit=aux,coverage=coverage)
    for name,g in rows.items():
        assert coverage[name]["scheduled"]==len(g)+coverage[name]["no_result"]+coverage[name]["missing_input"]
        out[name] = report(g)
        out[name]["examples"] = examples(g,locked,raw,ledger)
    assert out["archive"]["read"]["n"]==3540 and out["archive"]["segment"]["ref"]["hits"]==1652
    write_gz(OUT/"context-scores.json.gz",rows)
    (OUT/"context.json").write_bytes(encode(out))
    graded = balance.after(rows,truth,guards)
    extra = dict(revision=out["revision"],parent=out["ledger"],ledger=digest(guards),
                 audit={d:digest(v) for d,v in guards.items()},offers=offers,graded=graded)
    for name,g in rows.items():
        assert offers[name]["rows"]==coverage[name]["scheduled"] and graded[name]["rows"]==coverage[name]["scored"]
        extra[name] = balance.summary(g)
    (OUT/"protection.json").write_bytes(encode(extra))
    publish(extra)
    print("REP complete true")

if __name__=="__main__":
    run()
