"""Price change, prediction and risk audit. A price is eligible only when archived by model time."""
import subprocess
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from x20_turn_input import inputs
from x20_scene_source import read,digest
from x20_net_audit import DAY,JST,LIVE_REF,slate,settle,summary
from x20_net_quotes import latest
from x20_wall_model import racers
from x20_prior_scenario import scenario
from x20_cover_head import heads
from x20_cross_runner import runner


def load():
    root=Path("closing")
    def git(*args):
        return subprocess.check_output(["git","-C",str(root),*args],text=True)
    git("fetch","--no-tags","-q","--filter=blob:none","--shallow-since=2026-12-07T00:00:00+09:00","origin",LIVE_REF)
    assert git("rev-parse","HEAD").strip()==LIVE_REF
    paths=[f"live/{d}/timed/*/*-0{slot}.json" for d in ["2026-12-*",DAY] for slot in (8,9)]
    git("sparse-checkout","set","--no-cone",*["/"+p for p in paths])
    stamps={}
    for line in git("log","--first-parent","--format=@%ct","--name-only","--no-renames","--",*paths).splitlines():
        if line.startswith("@"):stamp=int(line[1:])
        elif line:stamps.setdefault(line,stamp)
    print("TIMES",len(stamps),flush=True)
    dec=inputs()
    live=read(Path("decisions")/DAY/"wall8.json")
    def get(x,d,k):
        return latest(root,read,stamps,d,k,datetime.fromtimestamp(x["cut"],JST),x["m"]) or {}
    for d,k,b,q,_,y in slate():
        if d>=DAY:continue
        x=dec[d][k][0]
        assert x["book"]==q["x"]["book"]
        yield d,k,b,q,x["book"],get(x,d,k),y
    for k,z in live["races"].items():
        if not z.get("result") or k in live["cancelled"]:continue
        y=dict(w=z["win"],pay=z["result"][2]-z.get("refund",0),refund=live["refundLanes"].get(k,""))
        ref={} if z.get("route") or z.get("cardSource",{}).get("scope")=="card-only" else get(z,DAY,k)
        yield DAY,k,z["p"],None,z["odds"],ref,y


def support(funds):
    result=Counter()
    for t,v in sorted(funds.items()):result[t[0]]+=v
    return {a:v/sum(result.values()) for a,v in result.items()}


def ideas(q,b,book):
    plan=scenario(q["f"],q["a"])
    runner0=runner(plan,q["a"],q["dist"])["boat"]
    head=heads(q["f"],"blend")
    head0=head["order"][0]
    base=dict(zip(head["order"],head["prob"]))
    prediction=(head0,runner0,base,b)
    options=dict.fromkeys(["base","blend","market"],prediction)
    if book:
        h=plan["boat"]
        odds={t:1/book[t] for t in sorted(book)}
        for mode,weight in (("blend",.5),("market",1)):
            prob={t:(q["dist"][t]**(1-weight))*(v**weight) for t,v in odds.items()}
            second=support({t[1:]:p for t,p in prob.items() if t[0]==h})
            market=support(odds)
            p={a:(1-weight)*base[a]+weight*market[a] for a in base}
            projected=max(p,key=p.get)
            add=max((t for t in prob if t not in b),key=prob.get)
            drop=min(b,key=prob.get)
            ts=[add if t==drop and prob[add]>prob[drop] else t for t in b]
            options[mode]=projected,max(second,key=second.get),p,ts
    return plan,options


def main():
    totals=defaultdict(Counter)
    tests=defaultdict(Counter)
    bets=defaultdict(list)
    signs=[]
    for d,k,b,q,book,ref,y in load():
        if q:plan,options=ideas(q,b,ref.get("odds"))
        if not y.get("w"):continue
        e=dict(y,day=d,v=k[:2])
        r=settle(e,b)
        current=ref.get("odds",book)
        signs.append((d,k,ref.get("observed"),[current.get(t) for t in b]))
        for group in (["jan"] if not q else ["dec","early" if d<"2026-12-19" else "mid" if d<"2026-12-25" else "late"]):
            c=totals[group]
            c.update(n=1,new=int(bool(ref)),got8=int(ref.get("slot")==8),fresh=int(bool(ref) and not book))
            for name,shown in [("before",book),("after",current)]:
                out=tests[group,name]
                out["marked"]+=any(0<shown.get(t,0)<8 for t in b)
                if r[4]:
                    quote=shown.get(e["w"],0)
                    lost=r[3]<800
                    out.update(tight=8<=quote<10,tightLoss=lost and 8<=quote<10,below10=lost and 0<quote<10)
                    out.update(hits=1,missing=not quote,loss=lost,flag=0<quote<8,
                               detected=lost and 0<quote<8,false=not lost and 0<quote<8,
                               missed=lost and not 0<quote<8)
            if not q:continue
            for name,(first,second,p,ts) in options.items():
                bets[group,name].append(settle(e,ts))
                if racers(y) and y.get("style"):
                    exact=(e["w"][0],y["style"])==(plan["boat"],plan["move"])
                    loss=sum((v-int(a==e["w"][0]))**2 for a,v in p.items())
                    tests[group,name].update(n=1,win=first==e["w"][0],runner=exact and second==e["w"][1],brier=loss)
    print("QUOTES",digest(signs))
    for g,c in totals.items():
        print("ELIG",g,dict(c))
        for n in ["before","after"]:print("FLAG",g,n,dict(tests[g,n]))
        if g=="jan":continue
        for n in ["base","blend","market"]:
            v=tests[g,n]
            a=summary(bets[g,n])
            print("LATE",g,n,v["n"],v["win"],v["runner"],round(v["brier"]/v["n"],6),a[1],a[6],a[7])
    assert totals["dec"]["n"]==3755 and totals["jan"]["n"]==143

if __name__=="__main__":main()
