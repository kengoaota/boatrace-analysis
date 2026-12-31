"""Same-cost simulations. Official maneuvers enter the score only after the day is sealed."""
from collections import Counter,defaultdict
from pathlib import Path
import os
from x20_article_base import OUT,load,write_gz,by,publish,part
from x20_article_rules import TRI,PAIR,freeze
from x20_order_check import stress
from x20_order_study import paired,compact
from x20_scene_source import digest,encode,LAST
from x20_scene_focus import details
from x20_replay_cash import settle
from x20_turn_model import E,S,M,Z,method

REFERENCE = "4d4af144aecc43dfd3a34dcc80ec9071ba7c687bdf6f75ded6c4b8ed9887172c"
SUBSETS = {"a10":"alert","a15":"fast","proxy":"fast","two":"two2","four":"four",
           "two_plus":"two2","four_plus":"four","tilt":"six"}

def outcome(d,k,y,p):
    e = dict(y,day=d,v=k[:2])
    plans = {}
    z = p["picks"]
    for name,tickets in z.items():
        t = z["base2" if len(tickets[0])==2 else "base"]
        a,b = settle(e,t),settle(e,tickets)
        assert a[2]==b[2] and a[2] in (800,500)
        plans[name]=(a[2],a[4],a[5],b[4],b[5],set(t)!=set(tickets))
    w = y["w"]
    move = method(y["style"])
    row = {x:p[x] for x in (*SUBSETS,"book","ex","rough","weather","featured","rule","usable")}
    row.update(day=d,venue=k[:2],key=k,w=w,style=move,sets={m:sorted(t) for m,t in z.items()},
               refund=bool(y["refund"]),period="early" if d<="2026-12-19" else "late",
               band="low" if y["pay"]<3000 else "mid" if y["pay"]<10000 else "high",
               plans=plans,pred="none",course=0)
    if p["axis"]:
        a=p["axis"]
        row["course"]=a["c"]
        row["pred"]=a["move"]
    row["calls"]={}
    def mark(label,a):
        if not a:
            return
        inside=p["line"][0]
        head=a["boat"]
        out=a["out"]
        row["calls"][label]=dict(head=head==w[0],right=bool(head==w[0] and move==a["move"]),
                   makuri=bool(head==w[0] and move==M),maku_z=bool(head==w[0] and move==Z),
                   sashi=bool(head==w[0] and move==S),out2=bool(head==w[0] and w[1]==out),
                   out3=bool(head==w[0] and w[2]==out),in2=bool(head==w[0] and w[1]==inside),
                   in3=bool(head==w[0] and w[2]==inside),inside=w[0]==inside,
                   escape_out=bool(w[0]==inside and w[1]==out),escape_x=bool(w[0]==inside and w[1]==head),
                   exact_out=bool(w[0]==head and move==a["move"] and w[1]==out),
                   exact_in=bool(w[0]==head and move==a["move"] and w[1]==inside))
    mark("axis",p["axis"])
    for field in ("alert","fast","proxy"):
        mark(field,max((s for s in p["rows"] if s[field]),key=lambda s:(s["sweep"],-s["c"]),default=None))
    for c in (2,3,4,5):
        if p["rows"]:
            mark(str(c),p["rows"][c-2])
    return row

def ledger(inputs,truth,audit):
    base = digest({d:{k:r["ref"] for k,r in g.items()} for d,g in inputs.items() if d<=LAST})
    assert base==REFERENCE
    led,aux=freeze(inputs,truth)
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"scenarios.json.gz",led)
    for d,q in aux.items():
        assert set(inputs[d])==set(led[d]) and q["history"]==audit[d]["n"]
        q.update(before=audit[d]["before"],truth=audit[d]["truth"])
    return led,aux

def collect(led,inputs,truth):
    coverage,rows=defaultdict(Counter),defaultdict(list)
    for d,day in sorted(led.items()):
        section=part(d)
        c=coverage[section]
        for k,y in sorted(truth[d].items()):
            c["scheduled"]+=1
            if k not in day:
                c["no_input"]+=1
                continue
            c["T"+str(inputs[d][k]["p"]["m"])]+=1
            if "w" not in y:
                c["no_result"]+=1
                continue
            c["scored"]+=1
            rows[section].append(outcome(d,k,y,day[k]))
    for s,g in rows.items():
        assert coverage[s]["scheduled"]==len(g)+coverage[s]["no_result"]+coverage[s]["no_input"]
    return rows,coverage

def counts(g,what="axis"):
    z=Counter()
    for r in g:
        if what in r["calls"]:
            z["n"]+=1
            z.update(r["calls"][what])
    return z

def summary(g):
    out={}
    for m in TRI+PAIR:
        z=details(g,m)
        z["stability"]=stress(g,m)
        out[m]=z
    out["probes"]={k:compact([r for r in g if r[k]],m) for k,m in SUBSETS.items()}
    out["signals"]={k:sum(r[k] for r in g) for k in (*SUBSETS,"book","ex","usable","refund")}
    out["alerts"]={s:counts(g,s) for s in ("alert","fast","proxy","axis")}
    out["site_check"]=by(g,lambda r:r["featured"],lambda a:{s:counts(a,s) for s in ("alert","fast")})
    out["predicted"]=by(g,lambda r:r["pred"],counts)
    out["pred_course"]=by([r for r in g if r["course"]],lambda r:r["course"],lambda a:by(a,lambda r:r["pred"],counts))
    out["two_declared"]=counts([r for r in g if r["two"]],"2")
    out["four_declared"]=counts([r for r in g if r["four"]],"4")
    for f in ("rule","pred","period","band","book","style","course"):
        out["by_"+f]=by(g,lambda r:r[f],lambda a:{m:compact(a,m) for m in TRI[1:]+PAIR[1:]})
    out["direct"]=paired(g,"always_out","split")
    out["prefer_in"]=paired(g,"always_in","split")
    out["dual_vs_out"]=paired(g,"always_out","always_in")
    return out

def run():
    inputs,truth,audit=load()
    led,aux=ledger(inputs,truth,audit)
    rows,c=collect(led,inputs,truth)
    out=dict(revision=os.environ.get("GITHUB_SHA"),reference=REFERENCE,ledger=digest(led),coverage=c,audit=aux)
    for s,g in rows.items():
        out[s]=summary(g)
    b=out["archive"]["base"]
    assert (b["n"],b["alt"]["hits"],b["alt"]["net"])==(3540,1668,-639170)
    write_gz(OUT/"scores.json.gz",rows)
    (OUT/"comparison.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
