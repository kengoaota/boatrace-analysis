"""Decompose the two article signals. Fixed slates, all venues, no production writes."""
from collections import Counter,defaultdict
import os
from x20_article_base import OUT,load,write_gz,by,publish,part
from x20_article_rules import M,S,Z,splice
from x20_article_study import ledger,collect,counts
from x20_order_check import stress
from x20_order_study import compact
from x20_scene_source import LAST,digest,encode
from x20_scene_rules import VENUES
from x20_scene_focus import details
from x20_order_balance import csv_write,ticket_list
from x20_replay_cash import settle

PARENT="ed9db7398f2147a5c92d4039d1be1448a0bb1bfa38b9e6f80d0be78a80bf81d3"
TRI=("only_x","only_i","relay","two_tri","four_tri","branch")
PAIR=("one2","keep2","keep3","type2","branch2")
TRACK=("two2","keep2","fast","branch")
def choose(p,r):
    """Pre-race only. The same eight or five tickets on every included race."""
    line=p["line"]
    inside=line[0]
    dist=r["dist"]
    top=sorted(dist,key=lambda t:(-dist[t],t))
    pair=Counter()
    for k in top:
        pair[k[:2]]+=dist[k]
    z=p["picks"]
    base,base2=z["base"],z["base2"]
    z.update({m:base[:] for m in TRI})
    z.update({m:base2[:] for m in PAIR})
    fast=max((s for s in p["rows"] if s["fast"]),key=lambda s:(s["sweep"],-s["c"]),default=None)
    p["sixteen"]=[top[:16],top[:16]]
    if fast:
        a,b=fast["boat"],fast["out"]
        p["x"]=a
        p["o"]=b
        pool=[k for k in top if k[0] in (inside,a) and k[1] in (inside,a,b)]
        assert len(pool)==16
        p["sixteen"][1]=pool
        for m,h in (("only_x",a),("only_i",inside)):
            z[m]=splice(base,[next(k for k in top if k.startswith(h+b))],1)
        # Keep X behind I when the attack fails. Hedge X-O-* if it succeeds.
        z["relay"]=splice(base,[next(k for k in top if k.startswith(h+j))
                               for h,j in ((a,b),(inside,a))],2)
    p["group2"]="none"
    if p["two"]:
        a=p["rows"][0]
        outer=sorted(("2"+c for c in line[2:]),key=lambda t:(-pair[t],t))
        # Extra tickets follow pre-race ranks. Duplicates leave prior bets in place.
        z["one2"]=splice(base2,outer[:1],1)
        z["keep2"]=splice(base2,outer[:2],2)
        z["keep3"]=splice(base2,outer[:3],3)
        z["two_tri"]=splice(base,[next(t for t in top if t.startswith(k)) for k in outer[:2]],2)
        p["group2"]="habit" if a["habit"] else "history" if a["lead"] is not None else "short"
        z["type2"]=z["two2"] if a["habit"] else z["keep2"]
    def support(a):
        return bool(a["alert"] or a["fast"] or a["habit"] or
                    (a["stgap"]>=.02 and a["margin"]>=0))
    p["route"]="base"
    a=p["axis"]
    if a and a["move"]==M and a["c"]==4 and support(a):
        follow=[t for t in top if t[0]==a["boat"] and a["out"] in t[1:]]
        z["four_tri"]=splice(base,follow[:2],2)
    if not p["weather"] or p["rough"]:
        p["route"]="weather"
    elif p["two"] and support(p["rows"][0]):
        p["route"]="two"
        z["branch2"]=z["keep2"]
        z["branch"]=z["two_tri"]
    elif a and a["move"]==M and a["c"]==4 and support(a):
        p["route"]="four"
        z["branch"]=z["four_tri"]
    elif fast:
        p["route"]="fast"
        z["branch"]=z["fast"]
    elif a and a["move"] in (S,Z):
        p["route"]="inside"
        z["branch"]=z["guard"]
    for m in TRI+PAIR:
        assert len(set(z[m]))==len(z[m])==(8 if m in TRI else 5)
        assert all(t in (dist if m in TRI else pair) for t in z[m])
    for m,keep in (("one2",4),("keep2",3),("keep3",2),("branch",6)):
        if m!="branch" or p["route"]!="inside":
            assert z[m][:keep]==(base if m in TRI else base2)[:keep]

def before(inputs,led):
    assert digest({d:q for d,q in led.items() if d<=LAST})==PARENT
    logs=defaultdict(list)
    for d,day in sorted(led.items()):
        for k,p in sorted(day.items()):
            r=inputs[d][k]
            choose(p,r)
            z=p["picks"]
            a=p["rows"][0] if p["two"] else None
            field=p["route"]
            x=p.get("x","")
            logs[part(d)].append([d,VENUES[int(k[:2])-1],str(int(k[-2:]))+"R",r["p"]["m"],
                p["line"] if p["ex"] else "",x,p.get("o",""),int(p["a10"]),int(p["two"]),
                a["lead"] if a else "",a["stgap"] if a else "",a["margin"] if a else "",
                int(a["habit"]) if a else "",field]+[ticket_list(z[m]) for m in
                ("base2","two2","keep2","base","fast","branch")])
    write_gz(OUT/"locked.json.gz",led)
    return {s:csv_write(OUT/(s+"-predictions.csv"),
        ["日付","場","R","締切前の分数","展示進入","最速条件X","外隣","0.10秒と順位条件","2まくり想定",
         "2のST順位優位","2の予測ST優位秒","2の展示優位百分の一秒","2の短期まくり優位","適用分岐",
         "2連単基準","2頭4点","2頭2点まで","3連単基準","最速条件2点","展開別8点"],lines) for s,lines in logs.items()}

def score(g,led,truth):
    csv=[]
    for row in g:
        d,k=row["day"],row["key"]
        p=led[d][k]
        y=truth[d][k]
        w=row["w"]
        row["pair"]=w[:2]
        row["route"]=p["route"]
        row["group2"]=p["group2"]
        row["fast_prefix"]=("I" if w[0]==p["line"][0] else "X" if w[0]==p.get("x") else "-")+(
                            "O" if w[1]==p.get("o") else "X" if w[1]==p.get("x") else "-")
        e=dict(y,day=d,v=k[:2])
        a,b=(settle(e,t) for t in p["sixteen"])
        assert a[2]==b[2]==1600
        row["plans"]["full16"]=(1600,a[4],a[5],b[4],b[5],set(p["sixteen"][0])!=set(p["sixteen"][1]))
        csv.append([d,VENUES[int(k[:2])-1],str(int(k[-2:]))+"R",w,row["style"],y["pay2"],y["pay"]]+[
            v for m in ("base2","two2","keep2","base","fast","branch") for v in row["plans"][m][3:5]])
    return csv_write(OUT/(part(g[0]["day"])+"-results.csv"),
           ["日付","場","R","着順","決まり手","2連単払戻","3連単払戻"]+
           [m+f for m in ("2連単基準","2頭4点","2頭2点まで","3連単基準","最速条件2点","展開別8点")
            for f in ("的中払戻","返還")],csv)

def summary(g):
    out={}
    for m in TRI+PAIR+("full16",):
        out[m]=details(g,m)
        out[m]["stability"]=stress(g,m)
    def cuts(races,ms=TRACK):
        return {m:compact(races,m) for m in ms}
    for field in ("venue","period","book","band","route"):
        out["by_"+field]=by(g,lambda r:r[field],cuts)
    a=[r for r in g if r["a15"]]
    t=[r for r in g if r["two"]]
    out["fast_subset"]=cuts(a,("fast","only_i","only_x","relay","full16"))
    out["two_subset"]=cuts(t,("two2",)+PAIR+("two_tri",))
    out["two_forecast"]=by(t,lambda r:r["group2"],lambda h:dict(
        counts=counts(h,"2"),stats=cuts(h,("two2","keep2"))))
    out["two_turn"]=by(t,lambda r:r["style"] if r["w"][0]=="2" else "other_winner",
                      lambda h:cuts(h,("two2","keep2","two_tri")))
    out["fast_turn"]=by(a,lambda r:r["fast_prefix"],lambda h:cuts(h,("fast","only_i","only_x")))
    out["where"]=by(t,lambda r:r["venue"],lambda h:dict(
        n=len(h),win=sum(r["w"][0]=="2" for r in h),m=sum(r["calls"]["2"]["makuri"] for r in h),
        outer=sum(r["pair"] in ("23","24","25","26") for r in h)))
    for m in ("two2","keep2"):
        def flips(win):
            idx,j=(3,1) if win else (1,3)
            return by([r for r in t if r["plans"][m][idx] and not r["plans"][m][j]],
                 lambda r:r["pair"],lambda h:[len(h),sum(r["plans"][m][idx] for r in h)])
        out[m+"_flip"]=dict(plus=flips(True),minus=flips(False))
        out[m+"_stress"]=details(t,m) if t else {}
    out["fast_stress"]=details(a,"fast") if a else {}
    out["early_examples"]={}
    for label,group,m in (("first2",t,"two2"),("firstX",a,"fast")):
        for r in group:
            d,k=r["day"],r["key"]
            p=ledgersafe(r,m)
            if not r["plans"][m][-1]:
                continue
            out["early_examples"][label]=[d,k,p["old"],p["new"],r["w"],r["style"]]
            break
    return out

def ledgersafe(r,m):
    ref="base2" if m=="two2" else "base"
    return dict(old=r["sets"][ref],new=r["sets"][m])

def run():
    inputs,truth,audit=load()
    led,aux=ledger(inputs,truth,audit)
    csv=before(inputs,led)
    rows,c=collect(led,inputs,truth)
    out=dict(revision=os.environ.get("GITHUB_SHA"),parent=PARENT,ledger=digest(led),
             audit={d:dict(earlier=q["history"],locked=digest(led[d])) for d,q in aux.items()},
             coverage=c,predictions=csv,results={})
    for s,g in rows.items():
        out["results"][s]=score(g,led,truth)
        out[s]=summary(g)
    a=out["archive"]
    assert (a["keep2"]["n"],a["keep2"]["ref"]["hits"],a["branch"]["ref"]["hits"])==(3540,2366,1668)
    assert (a["two_subset"]["two2"][6],a["fast_subset"]["fast"][6])==(70500,28150)
    write_gz(OUT/"evaluated.json.gz",rows)
    (OUT/"selection.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
