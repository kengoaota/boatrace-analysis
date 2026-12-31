"""As-of forecast first. Score on an identical slate and a fixed stake."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import gzip
import os
from x20_turn_input import inputs, coverage
from x20_turn_model import E,S,M,Z,O,method,History,forecast
from x20_scene_source import FIRST,LAST,encode,digest,pins
from x20_scene_focus import details,groups
from x20_scene_study import brief,pct
from x20_replay_cash import settle
from x20_turn_probe import analyze,display,event

def freeze(data):
    locked, audit, pending, truth = {}, {}, [], {}
    h = History()
    for d,rows in sorted(data.items()):
        dawn = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later = []
        for prev,k,y in pending:
            if prev < d and y["known"] < dawn:
                h.add(k[:2],y)
            else:
                later.append((prev,k,y))
        pending = later
        if d>=FIRST:
            locked[d] = {}
            for k,(x,_) in sorted(rows.items()):
                if "missing" in x:
                    continue
                assert x["m"] in (5,8) and x["at"]==x["cut"]-x["m"]*60
                assert all(0<max(v)<=x["at"] for v in x["provenance"].values())
                locked[d][k] = forecast(h,k[:2],x)
            audit[d] = dict(n=h.n,available=len(locked[d]),scheduled=len(rows),
                            before=digest({k:x for k,(x,_) in rows.items()}),ledger=digest(locked[d]))
        truth[d] = {k:y for k,(_,y) in rows.items()}
        if d>=FIRST:
            audit[d]["truth"] = digest(truth[d])
        pending.extend((d,k,y) for k,y in truth[d].items() if y.get("known"))
    return locked,truth,audit


def pick_examples(locked,data):
    # Inputs only, chronological order. Prefer a 3/4 counter in the middle group.
    d = LAST
    chosen = {}
    for k,p in sorted(locked[d].items(),key=lambda kv:(data[d][kv[0]][0]["at"],kv[0])):
        if not (p["ex"] and p["market"] and p["card"]):
            continue
        if p["group"]=="mixed" and p["counter"]["course"] not in (3,4):
            continue
        chosen.setdefault(p["group"],k)
    return chosen


def score(d,k,p,y):
    e = dict(y,day=d,v=k[:2])
    plans = {}
    def match(name,ref,alt):
        a,b = settle(e,ref),settle(e,alt)
        assert a[2]==b[2] and a[2] in (500,800)
        plans[name] = (a[2],a[4],a[5],b[4],b[5],set(ref)!=set(alt))
    for i,m in enumerate(("tri","pair")):
        match(m,p["neutral"][i],p["turn"][i])
        if p["market"]:
            match("book_"+m,p["quotes"][i],p["turn"][i])
    match("hedge",p["turn"][0],p["hedge"])
    w = y["w"]
    s = method(y.get("style"))
    def same(t):
        return t["boat"]==w[0] and t["move"]==s
    r = y.get("racers")
    lineup = "".join(sorted(r,key=lambda a:r[a][1])) if r else ""
    inside = p["line"][0]
    a = p["counter"]
    ca = a["boat"]
    return dict(day=d,venue=k[:2],key=k,plans=plans,group=p["group"],style=s,
                ex=p["ex"],entry=p["card"],book=p["market"],esc=p["escape"],
                lineup=("same" if lineup==p["line"] else "changed") if p["ex"] and r else "unknown",
                actual=w,post=w[0]=="1" and s==E,escape=s==E and w[0]==inside,win=w[0]==p["leader"]["boat"],
                lead=same(p["leader"]),two=same(p["leader"]) or same(p["second"]),
                branch=(s==E and w[0]==inside) or same(a),baseline=w[0]=="2" and s==S,
                counter=same(a),alt_win=ca==w[0],alt_move=a["move"],alt_boat=ca,
                main_follow=w in p["leader"]["follow"],alt_follow=w in a["follow"],
                inside2=w[1]==inside,outer2=bool(a["course"]<6 and w[1]==p["line"][a["course"]]),
                flank=a["course"],side=a["edge"],first=p["leader"]["boat"]+p["leader"]["move"],
                paid=y["pay"],refund=bool(y["refund"]))


def rates(g,*names):
    return {name:sum(r[name] for r in g) for name in names}


def reads(g):
    good = [r for r in g if r["style"]]
    no = [r for r in good if r["style"]!=E]
    win = [r for r in good if r["counter"]]
    return dict(n=len(good),p=pct(sum(r["esc"] for r in good),len(good)),
                **rates(good,"post","escape","win","lead","two","branch","counter","baseline","alt_win"),
                simple=sum(r["post"] or r["baseline"] for r in good),
                leader_other=sum(r["first"]!="1逃げ" for r in good),
                collapse=len(no),vs2=rates(no,"counter","baseline","alt_win"),
                second=rates(win,"inside2","outer2","alt_follow"),
                main_follow=sum(r["main_follow"] and r["lead"] for r in good),
                refunds=sum(r["refund"] for r in g))


def by(g,fn,f=reads):
    bins = defaultdict(list)
    for r in g:
        bins[fn(r)].append(r)
    return {k:f(v) for k,v in sorted(bins.items())}


def compact(g):
    a = reads(g)
    return [a[k] for k in ("n","escape","lead","branch","simple","collapse","counter","baseline")]


def report(g):
    out = {}
    out["reading"] = reads(g)
    out["bins"] = by(g,lambda r:r["group"])
    out["lineup"] = by(g,lambda r:r["lineup"],compact)
    out["moves"] = by(g,lambda r:r["alt_move"])
    out["courses"] = by(g,lambda r:r["flank"],compact)
    out["observed"] = by(g,lambda r:r["style"],compact)
    out["actual_attack"] = by(g,lambda r:r["alt_boat"]+r["alt_move"],compact)
    out["venue"] = by(g,lambda r:r["venue"],compact)
    out["period"] = by(g,lambda r:"early" if r["day"]<="2026-12-19" else "late",compact)
    out["market"] = by(g,lambda r:("book" if r["book"] else "none"),compact)
    out["odds_label"] = by(g,lambda r:"pay3000" if r["paid"]>=3000 else "under3000",compact)
    out["market_avail"] = len([r for r in g if r["book"]])
    for m in ("tri","pair","hedge","book_tri","book_pair"):
        sub = [r for r in g if m in r["plans"]]
        if not sub:
            continue
        out[m] = details(sub,m)
        out[m+"_bins"] = groups(sub,lambda r:r["group"],m)
        out[m+"_period"] = groups(sub,lambda r:"early" if r["day"]<="2026-12-19" else "late",m)
        if m in ("tri","pair"):
            out[m+"_venue"] = groups(sub,lambda r:r["venue"],m)
    return out


def main():
    data = inputs()
    c = coverage(data)
    assert c["scheduled"]==3648 and c["matched"] and c["ex"] and c["book"]
    locked,truth,audit = freeze(data)
    path = Path("turn-report")
    path.mkdir(exist_ok=True)
    picks = pick_examples(locked,data)
    (path/"forecasts.json.gz").write_bytes(gzip.compress(encode(locked),mtime=0))
    (path/"commentary.json.gz").write_bytes(gzip.compress(encode({
        d:{k:display(p) for k,p in day.items()} for d,day in locked.items()}),mtime=0))
    probes = defaultdict(list)
    rows = defaultdict(list)
    missing = defaultdict(Counter)
    for d,day in sorted(locked.items()):
        label = "archive" if d<=LAST else "transition" if d<"2027-01-01" else "forward"
        for k,y in truth[d].items():
            if k not in day or "w" not in y:
                missing[label][("input" if k not in day else "available")+"_"+("paid" if "w" in y else "unsettled")] += 1
                continue
            rows[label].append(score(d,k,day[k],y))
            probes[label].append(event(d,k,day[k],y))
    assert len(rows["archive"])==c["matched"]
    examples = {}
    for group,k in picks.items():
        p,y = locked[LAST][k],truth[LAST][k]
        examples[group] = dict(key=k,at=data[LAST][k][0]["at"],observed=[y.get("w"),y.get("style")],
                               note=display(p),trace=p["trace"],
                               **{f:p[f] for f in ("line","m","start","trial","time","sea","inside","leader","counter","turn")})
    out = dict(supply=c,missing=missing,source=digest(data),ledger=digest(locked),
               revision=os.environ.get("GITHUB_SHA"),examples=examples,audit=audit,pins=pins())
    for name,sub in rows.items():
        out[name] = report(sub)
        out[name]["original_hash"] = digest({
            d:{k:{f:v for f,v in p.items() if f!="trace"} for k,p in day.items()}
            for d,day in locked.items() if (d<=LAST if name=="archive" else
            d=="2026-12-31" if name=="transition" else d>="2027-01-01")})
        for key,value in analyze(probes[name]).items():
            out[name]["probe_"+key] = value
    (path/"results.json").write_bytes(encode(out))
    (path/"scored.json.gz").write_bytes(gzip.compress(encode(rows),mtime=0))
    (path/"duels.json.gz").write_bytes(gzip.compress(encode(probes),mtime=0))
    for k,v in out.items():
        if k in rows:
            for key,value in v.items():
                print("TURN",k+"."+key,encode(value).decode())
        elif k in ("pins","audit","examples"):
            for d,q in v.items():
                print("TURN",k+"."+d,encode(q).decode())
        else:
            print("TURN",k,encode(v).decode())
    print("REP complete true")

if __name__ == "__main__":
    main()
