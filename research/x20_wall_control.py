"""Keep the same formation and ticket budget, vary only the information used to choose X."""
from collections import defaultdict
from datetime import datetime
import os
from x20_wall_replay import make,collect,OUT,write_gz,publish,part,details,stress,compact,paired
from x20_wall_rules import order_adjust,change,racers,Past
from x20_wall_review import merge,freeze_csv,attach
from x20_order_ledger import by
from x20_scene_source import digest,encode,FIRST,LAST

ROOT="acdc14c540071bf513fc80c8a4f550bd67ef7bba2794f5de084087726cb2a657"
TYPES=("previous","fixedwin","course","venue","st","personal")
THRESHOLDS={"s08":.08,"s12":.12}
KEYS=TYPES+tuple(THRESHOLDS)+("raw","rawst","rawvenue")
def propose(p,q,prob,limit):
    z=p["picks"]
    prev=z["base"]
    a=q["boat"]
    line=p["line"]
    c=line.index(a)+1
    if q["prob"]<limit or c==6:
        return prev[:]
    def eligible(t):
        return t[0]==a and (t[1]!=line[0] if c==2 else line[c] in t[1:])
    add=min((t for t in prob if eligible(t)),key=lambda t:(-prob[t],t))
    chosen=change(prev,add)
    return merge(prev,z["original"],chosen)[2]

def controls(p,r,mix):
    z=p["picks"]
    for name in KEYS:
        source={"raw":"personal","rawst":"st","rawvenue":"venue"}.get(name,name if name in TYPES else "personal")
        weights=r["dist"] if name.startswith("raw") else mix
        z[name]=propose(p,p["reads"][source],weights,THRESHOLDS.get(name,.10))
        assert len(z[name])==len(set(z[name]))==8 and z[name][:6]==z["base"][:6]
    assert z["personal"]==z["both"]

def make_controls(choices,inputs,truth,forecasts,log):
    assert digest({d:v for d,v in choices.items() if d<=LAST})==ROOT
    h=Past()
    queue=[]
    for d,day in sorted(truth.items()):
        cutoff=datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        keep=[]
        for when,v,y in queue:
            if when<d and y["known"]<cutoff:
                h.update(when,v,y)
            else:
                keep.append((when,v,y))
        queue=keep
        if d>=FIRST:
            assert h.n==log[d]["history"]
            for k,p in sorted(choices[d].items()):
                r=inputs[d][k]
                prob=order_adjust(dict(sorted(r["dist"].items())),forecasts[d][k],h,k[:2])
                controls(p,r,prob)
        for k,y in sorted(day.items()):
            if y.get("known") and racers(y):
                queue.append((d,k[:2],y))
    write_gz(OUT/"selectors.json.gz",choices)

def compare(g):
    out={}
    for key in KEYS:
        stats=details(g,key)
        stats["stress"]=stress(g,key)
        name=key if key in TYPES else {"rawst":"st","rawvenue":"venue"}.get(key,"personal")
        stat=[r for r in g if r["pred"][name]["prob"]>=THRESHOLDS.get(key,.10)]
        stats["calls"]=[len(stat),sum(r["sweep"][name] for r in stat)]
        out[key]=stats
    def short(group):
        return {m:compact(group,m) for m in KEYS}
    for label in ("period","book","card","band"):
        out["by_"+label]=by(g,lambda r:r[label],short)
    out["delta"]={}
    for i,j in [("previous","personal"),("fixedwin","personal"),("course","personal"),
                ("venue","personal"),("st","personal"),("raw","personal"),("rawst","raw"),
                ("rawvenue","raw"),("rawvenue","personal")]:
        d=paired(g,i,j)
        def count(group):
            a,b=compact(group,i),compact(group,j)
            return [len(group),b[3]-a[3],b[6]-a[6]]
        d["period"]=by(g,lambda r:r["period"],count)
        d["venue_n"]=by(g,lambda r:r["venue"],count)
        out["delta"][i+"_to_"+j]=d
    # Descriptive sensitivity only. Never used to choose a ticket.
    n=out["personal"]["calls"][0]
    out["equal_count"]={m:sum(r["sweep"][m] for r in sorted(g,key=lambda r:(-r["pred"][m]["prob"],
                         r["day"],r["key"]))[:n]) for m in TYPES}
    return out

def run():
    inputs,truth,f,choices,pairs,log=make()
    info=freeze_csv(inputs,choices,f,truth)
    make_controls(choices,inputs,truth,f,log)
    rows,_,stats=collect(inputs,truth,f,choices)
    out=dict(revision=os.environ.get("GITHUB_SHA"),parent=ROOT,forecasts=info,
             results={},ledger=digest(choices),coverage=stats)
    for s,g in rows.items():
        out["results"][s]=attach(g,choices,f,truth)
        out[s]=compare(g)
    assert out["archive"]["personal"]["gain"]==25060
    assert info["archive"]["sha256"]=="dd3410852b666c07fa00ef49e0695246331ad6cb34fe08e80f38ae9bdb3fe523"
    assert out["results"]["archive"]["sha256"]=="5accab61d72c11849bf8b5342d145e4f2f681d0488360225a9c83971a3bd8a1e"
    (OUT/"controls.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
