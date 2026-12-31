"""Measure classification before modifying any tickets. One forecast per race and method."""
from collections import defaultdict,Counter
from pathlib import Path
from math import log
import gzip,json,os
from x20_article_base import load,by,write_gz,publish,part
from x20_scene_source import digest,encode,LAST
from x20_wall_model import freeze,branch,flags,racers,MODELS,M,S,Z,O

OUT=Path("wall-report")

def one(g,actual,guess):
    b=sum(actual(r) for r in g)
    n=len(g)
    return [n,b,round(sum(guess(r) for r in g),2),round(sum((actual(r)-guess(r))**2 for r in g)/n,6) if n else None]

def bucket(prob):
    return "low" if prob<.04 else "mid" if prob<.10 else "high"

def score(d,k,l,y):
    line=l["line"]
    pred=l["rows"]
    i=line[0]
    w=y["w"][0]
    r=dict(day=d,venue=k[:2],key=k,period="early" if d<="2026-12-19" else "late",
           win=w,inside=w==i,entry=l["card"],ex=l["ex"],book=l["market"],
           refund=bool(y["refund"]),style=branch(y),lead=i,heard=racers(y),stable=False,info={},byboat={})
    if racers(y):
        r["stable"]=all(y["racers"][a][1]==c for c,a in enumerate(line,1))
    for a in line[1:]:
        e=pred[a]
        near,clear=flags(y,line,a) if racers(y) else (None,None)
        r["byboat"][a]=dict(e,near_y=near,clear_y=clear,head=w==a,
            success=w==a and r["style"]==M,inside=w==i,style=r["style"],
            hitout=(e["c"]<6 and w==a and y["w"][1]==line[e["c"]]),
            win_i_out=(e["c"]<6 and w==i and y["w"][1]==line[e["c"]]),
            stable=r["stable"],d=d,key=k)
    for key in ("old","win","tuned"):
        a=max(line,key=lambda a:pred[a][key])
        r["info"][key]=[a==w,pred[i][key],sum((pred[t][key]-(w==t))**2 for t in line)]
    for m in MODELS:
        a=max(line[1:],key=lambda t:pred[t]["moves"][m][M]*pred[t]["old" if m=="old" else "win"])
        r[m]=dict(a=a,p=pred[a]["moves"][m][M]*pred[a]["old" if m=="old" else "win"])
    return r

def measure(g):
    b=[x for r in g if r["heard"] for x in r["byboat"].values()]
    out={"n":len(g),"line_ok":sum(r["stable"] for r in g if r["ex"]),
         "line_n":sum(r["ex"] and r["heard"] for r in g),"start":{},"head":{}}
    for k in ("near","clear"):
        def rate(a):
            return one(a,lambda r:r[k+"_y"],lambda r:r[k])
        out["start"][k]=dict(base=one(b,lambda r:r[k+"_y"],lambda r:r[k+"0"]),model=rate(b),
            by_edge=by(b,lambda r:"fav" if r[k]-r[k+"0"]>=.08 else "lag" if r[k]-r[k+"0"]<=-.08 else "other",rate))
    for key in ("old","win","tuned"):
        out["head"][key]=dict(correct=sum(r["info"][key][0] for r in g),
           brier=round(sum(r["info"][key][2] for r in g)/len(g),6),
           inside=one(g,lambda r:r["inside"],lambda r:r["info"][key][1]))
    def test(h,m):
        def prob(r):
            return r["moves"][m]
        n=len(h)
        acc=sum(max(prob(r),key=prob(r).get)==r["style"] for r in h)
        brier=sum(sum((p-(r["style"]==s))**2 for s,p in prob(r).items()) for r in h)
        loss=-sum(log(max(prob(r)[r["style"]],.000001)) for r in h)
        return [n,acc,round(brier/n,6),round(loss/n,6)]+one(h,lambda r:r["success"],lambda r:prob(r)[M])[1:]
    def outcome(a):
        return [len(a),sum(x["success"] for x in a),sum(x["head"] for x in a),
                sum(x["inside"] for x in a),sum(x["hitout"] for x in a),sum(x["win_i_out"] for x in a)]
    won=[r for r in b if r["head"]]
    def grade(h):
        return {m:test(h,m) for m in MODELS} if h else {}
    out["style"]=grade(won)
    out["style_course"]=by(won,lambda x:x["c"],grade)
    out["style_hist"]=by(won,lambda x:"past_win" if x["past"] else "known" if x["card"] else "none",grade)
    out["stable"]=grade([r for r in won if r["stable"]])
    out["model"]={}
    for m in MODELS:
        def capture(h):
            return one(h,lambda r:r["byboat"][r[m]["a"]]["success"],lambda r:r[m]["p"])
        out["model"][m]=dict(all=capture(g),vol=by(g,lambda r:bucket(r[m]["p"]),capture),
            common=one(b,lambda r:r["success"],lambda r:r["moves"][m][M]*r["old" if m=="old" else "win"]))
    member=[r for r in b if r["c"] in (2,3,4,5)]
    def state(x):
        if not x["card"]:
            return "unknown"
        if x["adj"]<.02:
            return "behind" if x["adj"]<=-.02 else "even"
        return "clear" if x["min_gap"]>=.02 else "blocked"
    def tally(h):
        return outcome(h)+[sum(x["near_y"] for x in h),sum(x["clear_y"] for x in h)]
    out["gap"]=by(member,state,tally)
    out["course"]=by(member,lambda r:r["c"],lambda z:by(z,state,tally))
    out["chips"]=by(member,lambda r:r["c"],lambda z:by(z,lambda r:r["clear"]-r["clear0"]>=.08,tally))
    out["actual"]=by(member,lambda r:"all" if r["clear_y"] else "some" if r["near_y"] else "not",outcome)
    out["paired"]=by(g,lambda r:r["player"]["a"]==r["old"]["a"],lambda q:{
        m:outcome([r["byboat"][r[m]["a"]] for r in q]) for m in ("player","old")})
    out["preset"]=by(g,lambda r:r["player"]["p"]>=.10,lambda h:outcome([r["byboat"][r["player"]["a"]] for r in h]))
    return out

def build(inputs,truth,audit):
    forecasts,logbook=freeze(inputs,truth)
    for d,g in forecasts.items():
        assert set(g)==set(inputs[d]) and logbook[d]["history"]==audit[d]["n"]
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"start.json.gz",forecasts)
    return forecasts,logbook

def run():
    inputs,truth,audit=load()
    f,book=build(inputs,truth,audit)
    results=defaultdict(list)
    for d,g in sorted(f.items()):
        for k,l in sorted(g.items()):
            y=truth[d][k]
            if y.get("w"):
                results[part(d)].append(score(d,k,l,y))
    out=dict(revision=os.environ.get("GITHUB_SHA"),ledger=digest(f),audit=book)
    for s,g in results.items():
        m=measure(g)
        for key in ("period","book","entry"):
            def subset(h):
                a=measure(h)
                return {k:a[k] for k in ("head","style","model","preset")}
            m["by_"+key]=by(g,lambda r:r[key],subset)
        out[s]=m
    assert out["archive"]["n"]==3540
    (OUT/"ability.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
