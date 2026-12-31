"""Paired evaluation of the starts and the fixed-cost research ledger."""
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
import json,gzip,os
from x20_scene_source import LAST,digest,encode
from x20_article_base import load,by,write_gz,publish,part
from x20_article_study import ledger
from x20_article_select import before
from x20_article_check import PREV
from x20_wall_read import OUT,build
from x20_wall_model import flags,M,branch,racers
from x20_wall_rules import TRI,PAIR,seal,priority,match,candidates,state
from x20_order_study import paired,compact
from x20_order_check import stress
from x20_scene_focus import details
from x20_replay_cash import settle

START="27abecf4980f7051591e5deefa907e19ac2c28993fb2822f6ba006fa12ca50c8"
def previous(inputs,truth,audit):
    fold=Path("wall-cache")
    fold.mkdir(exist_ok=True)
    path=fold/(START+"-"+PREV+".gz")
    if path.exists() and max(inputs)<=LAST:
        forecasts,tests=json.loads(gzip.decompress(path.read_bytes()))
    else:
        forecasts,_=build(inputs,truth,audit)
        tests,_=ledger(inputs,truth,audit)
        before(inputs,tests)
    assert digest({d:g for d,g in forecasts.items() if d<=LAST})==START
    assert digest({d:g for d,g in tests.items() if d<=LAST})==PREV
    if not path.exists() and max(inputs)<=LAST:
        write_gz(path,[forecasts,tests])
    return forecasts,tests

def make():
    inputs,truth,audit=load()
    f,prior=previous(inputs,truth,audit)
    pairs=match(inputs,f)
    choices,log=seal(inputs,truth,f,prior,audit)
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"frozen.json.gz",choices)
    write_gz(OUT/"matching.json.gz",pairs)
    return inputs,truth,f,choices,pairs,log

def assess(y,r,f,a):
    if not racers(y):
        return None
    line=f["line"]
    w=y["w"][0]
    st=f["rows"][a]
    x=r["x"]["entry"][a]
    near,clear=flags(y,line,a)
    return dict(course=st["c"],field=state(st),gap=st["adj"],winrate=x[4],card=x[0],
                success=int(w==a and branch(y)==M),win=int(w==a),inside=int(w==line[0]),
                near=near,clear=clear,steady=all(y["racers"][u][1]==i for i,u in enumerate(line,1)),
                book=f["market"],seen=bool(st["past"]),ex=f["ex"],pre=priority(st))

def check_pairs(pairs,inputs,truth,f,focus):
    def info(key):
        d,k,a=key
        return assess(truth[d][k],inputs[d][k],f[d][k],a)
    results=[]
    for i,j in pairs:
        a,b=info(i),info(j)
        if a and b:
            assert a["course"]==b["course"] and i[1][:2]==j[1][:2] and a["field"]!=b["field"]
            results.append(dict(venue=i[1][:2],left=a,right=b,course=a["course"],same=a["steady"] and b["steady"]))
    def count(group):
        z={}
        for f1 in ("success","inside","win","near","clear"):
            p=[(r["left"][f1],r["right"][f1]) for r in group]
            z[f1]=[sum(a for a,b in p),sum(b for a,b in p),sum(a and not b for a,b in p),sum(b and not a for a,b in p)]
        z["n"]=len(group)
        if group:
            for f1 in ("gap","winrate","pre"):
                z[f1]=[round(sum(r[k][f1] for r in group)/len(group),5) for k in ("left","right")]
        return z
    out=dict(n_before=len(pairs),all=count(results),by_course=by(results,lambda r:r["course"],count),
             stable=count([r for r in results if r["same"]]))
    buckets=by(results,lambda r:r["venue"],count)
    if len(buckets)>=2:
        rng=Random(314)
        pool=list(buckets.values())
        for field in ("success","inside"):
            dist=[]
            for _ in range(3000):
                rep=rng.choices(pool,k=len(pool))
                dist.append(round(100*sum(r[field][0]-r[field][1] for r in rep)/sum(r["n"] for r in rep),3))
            out["range_"+field]=[sorted(dist)[i] for i in (74,2924)]
    def summary(g):
        return [len(g)]+[sum(r[k] for r in g) for k in ("success","inside","win","near","clear")]
    for name in ("course","steady","seen","ex","book","period","venue"):
        out[name]=by(focus,lambda q:q[name],lambda rows:by(rows,lambda q:q["field"],summary))
    return out

def collect(inputs,truth,f,choices):
    stats,rows,focus=defaultdict(Counter),defaultdict(list),defaultdict(list)
    for d,day in sorted(choices.items()):
        s=part(d)
        counter=stats[s]
        for k,y in sorted(truth[d].items()):
            counter["scheduled"]+=1
            if k not in day:
                counter["no_input"]+=1
                continue
            p=day[k]
            z=f[d][k]
            counter["T"+str(inputs[d][k]["p"]["m"])]+=1
            if not y.get("w"):
                counter["no_result"]+=1
                continue
            counter["scored"]+=1
            w=y["w"]
            a=p["focal"]
            period="early" if d<="2026-12-19" else "late"
            for t in candidates(z):
                member=assess(y,inputs[d][k],z,t)
                if member:
                    focus[s].append(dict(member,venue=k[:2],period=period))
            e=dict(y,v=k[:2],day=d)
            plans={}
            tabs=p["picks"]
            for m,t in tabs.items():
                # Later hypotheses may add names. Determine the product from the tickets.
                size=len(t[0])
                assert size in (2,3) and len(t)==(8 if size==3 else 5)
                base=tabs["base" if size==3 else "base2"]
                x0,x1=settle(e,base),settle(e,t)
                assert x0[2]==x1[2] and x0[2] in (800,500)
                plans[m]=(x0[2],x0[4],x0[5],x1[4],x1[5],set(t)!=set(base))
            rows[s].append(dict(day=d,venue=k[:2],key=k,field=p["field"],w=w,style=branch(y),card=z["card"],
                  book=z["market"],ex=z["ex"],period=period,hot=p["hot"],head=a==w[0],refund=bool(y["refund"]),
                  course=z["rows"][a]["c"] if a else 0,inside=w[0]==p["inside"],
                  success=a==w[0] and branch(y)==M,plans=plans,sets={m:sorted(t) for m,t in tabs.items()},
                  band="high" if y["pay"]>=10000 else "mid" if y["pay"]>=3000 else "low"))
    return rows,focus,stats

def summary(g):
    out={}
    for m in TRI+PAIR:
        s=details(g,m)
        s["stress"]=stress(g,m)
        out[m]=s
    def grouped(h):
        return {m:compact(h,m) for m in ("near","clear","switch","route","out","guard","soft","article",
                            "near2","clear2","switch2","route2","out2","guard2","soft2","article2")}
    for key in ("field","period","book","course","band"):
        out["by_"+key]=by(g,lambda r:r[key],grouped)
    out["focal"]=by(g,lambda r:r["field"],lambda h:[len(h),sum(r["success"] for r in h),
                                         sum(r["head"] for r in h),sum(r["inside"] for r in h)])
    out["delta"]={}
    for first,second in [("near","switch"),("switch","route"),("plain","allmix"),("original","switch")]:
        for suf in ("","2"):
            out["delta"][first+"_to_"+second+suf]=paired(g,first+suf,second+suf)
    return out

def run():
    inputs,truth,f,choices,pairs,log=make()
    rows,focus,stats=collect(inputs,truth,f,choices)
    out=dict(revision=os.environ.get("GITHUB_SHA"),start=START,prior=PREV,ledger=digest(choices),
             matching=digest(pairs),coverage=stats,audit=log)
    for s,g in rows.items():
        out[s]=summary(g)
        out[s]["comparisons"]=check_pairs(pairs.get(s,[]),inputs,truth,f,focus[s])
    z=out["archive"]
    assert [z[m]["alt"]["hits"] for m in ("original","base","original2","base2")]==[1668,1671,2366,2366]
    assert z["base"]["alt"]["net"]==-602840 and z["base2"]["alt"]["net"]==-370220
    write_gz(OUT/"scores.json.gz",rows)
    (OUT/"outcome.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
