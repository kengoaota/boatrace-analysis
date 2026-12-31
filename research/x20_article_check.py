"""Falsification checks for one inside-outer ticket and the influence of 2-6."""
from collections import defaultdict
import os
from x20_article_base import OUT,load,write_gz,by,publish,part
from x20_article_rules import splice
from x20_article_study import ledger,collect
from x20_article_select import before
from x20_order_check import stress
from x20_order_study import compact
from x20_scene_source import LAST,digest,encode
from x20_scene_rules import VENUES
from x20_scene_focus import details
from x20_order_balance import csv_write,ticket_list

PREV="109b2f278897d03586d15b0f24c8f170f01fd26c18a321792fb1f5fbf12088bc"
FOLLOW=("only_i","control","no26","add26","one2","two2")
CSV=("base","only_i","control","base2","one2","two2","no26","add26")
NAMES=["3連単基準","イン外隣","最速差未満対照","2連単基準","2頭1点","2頭4点","2頭3〜5","2頭6のみ"]

def prepare(p,r):
    """Nearest comparisons below the article's gap. These are diagnostics only."""
    z=p["picks"]
    z["no26"]=splice(z["base2"],["23","24","25"],3) if p["two"] else z["base2"]
    z["add26"]=splice(z["base2"],["26"],1) if p["two"] else z["base2"]
    z["control"]=z["base"]
    p["match"]=None
    if not p["rows"]:
        return
    times=r["p"]["time"]
    rows=[s for s in p["rows"] if times[s["c"]-1]==min(times)]
    if not rows:
        return
    x=max(rows,key=lambda s:(s["fast"],s["sweep"],-s["c"]))
    lead=p["line"][0]+x["out"]
    candidate=min((t for t in r["dist"] if t.startswith(lead)),key=lambda t:(-r["dist"][t],t))
    tickets=splice(z["base"],[candidate],1)
    if p["a15"]:
        assert x["fast"] and x["boat"]==p["x"] and tickets==z["only_i"]
    else:
        z["control"]=tickets
    p["match"]=dict(c=x["c"],x=x["boat"],gap=x["margin"],prefix=lead,choice=candidate,
                    case=x["fast"],escape=r["p"]["escape"],st=x["stgap"],habit=x["habit"],
                    lead=x["lead"],start=x["alert"],calm=p["weather"] and not p["rough"])
    assert z["base"][:7]==tickets[:7]

def match(records):
    """Same venue, same X course and at most 10 pp escape difference. Without replacement."""
    sides=defaultdict(lambda:[[],[]])
    for i,v in sorted(records.items()):
        if v:
            sides[i[1][:2],v["c"]][int(v["case"])].append(i)
    edges=[]
    for controls,cases in sides.values():
        for a in cases:
            for b in controls:
                gap=abs(records[a]["escape"]-records[b]["escape"])
                if gap<=.10+1e-9:
                    edges.append((round(gap,7),a,b))
    used=set()
    pairs=[]
    for gap,a,b in sorted(edges):
        if a in used or b in used:
            continue
        used.update((a,b))
        pairs.append([a,b])
    return pairs

def lock(inputs,led,truth):
    assert digest({d:g for d,g in led.items() if d<=LAST})==PREV
    rows=defaultdict(list)
    pool=defaultdict(dict)
    for d,day in sorted(led.items()):
        for k in sorted(truth[d]):
            base=[d,VENUES[int(k[:2])-1],str(int(k[-2:]))+"R"]
            s=part(d)
            if k not in day:
                rows[s].append(base+["入力欠測"]+[""]*(10+len(CSV)))
                continue
            p=day[k]
            r=inputs[d][k]
            prepare(p,r)
            q=p["match"]
            pool[s][d,k]=q
            attrs=["x","c","gap","prefix","choice"]
            vals=[q[t] for t in attrs] if q else [""]*len(attrs)
            rows[s].append(base+["予測あり",r["p"]["m"],p["line"] if p["ex"] else "",
                 round(100*r["p"]["escape"],3),int(p["a15"]),int(p["two"])]+vals+
                 [ticket_list(p["picks"][m]) for m in CSV])
    pairs={s:match(p) for s,p in pool.items()}
    write_gz(OUT/"matched.json.gz",pairs)
    write_gz(OUT/"frozen.json.gz",led)
    info={s:csv_write(OUT/(s+"-all.csv"),["日付","場","R","状態","締切前の分数","展示進入",
          "予測逃げ％","0.15秒条件","2まくり想定","展示最速候補","候補コース","内隣との差百分の一秒",
          "イン外隣の順","対象出目"]+NAMES,g) for s,g in rows.items()}
    return pairs,info

def review(g,led,pairs):
    csv=[]
    ix={}
    ex=[]
    for r in g:
        d,k=r["day"],r["key"]
        p=led[d][k]
        ix[d,k]=r
        r["cmp"]=q=p["match"]
        r["route"]=bool(q and r["w"][:2]==q["prefix"])
        r["exact"]=bool(q and r["w"]==q["choice"])
        r["winner"]=bool(q and r["w"][0]==q["x"])
        r["is_hit"]=bool(q and r["w"][0]==q["prefix"][0])
        csv.append([d,VENUES[int(k[:2])-1],str(int(k[-2:]))+"R",r["w"],r["style"]]+[
           v for m in CSV for v in r["plans"][m][3:5]])
        _,a,rf,b,rr,_=r["plans"]["only_i"]
        if bool(a)!=bool(b):
            z=p["picks"]
            old,=set(z["base"])-set(z["only_i"])
            ex.append([d,k,p["line"],q["x"],q["gap"],old,q["choice"],r["w"],r["style"],b+rr-a-rf])
    info=csv_write(OUT/(part(g[0]["day"])+"-scored.csv"),["日付","場","R","着順","決まり手"]+
        [label+key for label in NAMES for key in ("的中払戻","返還")],csv)
    out=dict(results=info,flips=ex)
    for m in FOLLOW:
        out[m]=details(g,m)
        out[m]["stability"]=stress(g,m)
    valid=[(ix[tuple(a)],ix[tuple(b)]) for a,b in pairs if tuple(a) in ix and tuple(b) in ix]
    cases=[r for r in g if r["a15"]]
    controls=[r for r in g if r["cmp"] and not r["a15"]]
    def compare(h,m="only_i"):
        return dict(stats=compact(h,m),lead=sum(r["is_hit"] for r in h),win=sum(r["winner"] for r in h),
            route=sum(r["route"] for r in h),exact=sum(r["exact"] for r in h),
            mean=round(sum(r["cmp"]["escape"] for r in h)/len(h),5) if h else None)
    out["match"]=dict(n_before=len(pairs),n=len(valid),case=compare([a for a,b in valid]),
        control=compare([b for a,b in valid],"control"),
        caseonly=sum(a["route"] and not b["route"] for a,b in valid),
        ctrlonly=sum(b["route"] and not a["route"] for a,b in valid))
    out["all_fast"]=compare(cases)
    out["all_other"]=compare(controls,"control")
    if cases:
        out["if_fast"]=details(cases,"only_i")
    for key in ("habit","start","calm","c"):
        out["case_"+key]=by(cases,lambda r:r["cmp"][key],compare)
    out["case_st"]=by(cases,lambda r:r["cmp"]["st"]>0,compare)
    for key in ("venue","period","book","band"):
        out["by_"+key]=by(g,lambda r:r[key],lambda z:{
              m:compact(z,m) for m in ("only_i","one2","two2","no26")})
    out["fast_venues"]=by(cases,lambda r:r["venue"],compare)
    out["two_detail"]=by([r for r in g if r["two"]],lambda r:r["w"][:2]=="26",
                         lambda z:{m:compact(z,m) for m in ("two2","no26","add26")})
    return out

def run():
    inputs,truth,audit=load()
    led,_=ledger(inputs,truth,audit)
    before(inputs,led)
    pairs,csv=lock(inputs,led,truth)
    rows,c=collect(led,inputs,truth)
    out=dict(revision=os.environ.get("GITHUB_SHA"),parent=PREV,ledger=digest(led),matched=digest(pairs),
             coverage=c,predictions=csv)
    for s,g in rows.items():
        out[s]=review(g,led,pairs.get(s,[]))
    assert out["archive"]["only_i"]["gain"]==36330 and out["archive"]["two2"]["gain"]==70500
    assert csv["archive"]["rows"]==3648
    write_gz(OUT/"comparison-rows.json.gz",rows)
    (OUT/"checks.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
