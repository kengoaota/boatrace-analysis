"""Isolate changes to the challenger, and test conflicts with the earlier tickets."""
from datetime import datetime
from collections import Counter,defaultdict
import os
from x20_wall_replay import make,collect,OUT,write_gz,publish,part,details,stress,compact,paired
from x20_wall_rules import M,state,priority
from x20_order_balance import csv_write,ticket_list,JST
from x20_runner_replay import identity
from x20_order_ledger import by
from x20_scene_source import digest,encode,LAST

PARENT="38d321ed2409e857aca625bab5dd9fa905a737be52d83728143c7672b0277c49"
SCENARIOS={"none":"内隣差の条件外","clear":"内側全艇に先行予想","blocked":"内側に速い艇"}
TAGS=("base","article","protect","both","agree","base2","article2","protect2","both2","agree2")
LABELS=("前回8点","追走8点","前回優先8点","両立8点","裏付け8点","前回5点","追走5点","前回優先5点","両立5点","裏付け5点")

def sweep(f):
    line=f["line"]
    scores=f["rows"]
    hats={"previous":("old","old"),"fixedwin":("win","old"),"course":("win","fixed"),
          "venue":("win","venue"),"st":("win","wall"),"personal":("win","player")}
    est={}
    for key,(head,cond) in hats.items():
        pred={a:scores[a][head]*scores[a]["moves"][cond][M] for a in line[1:]}
        a=max(pred,key=pred.get)
        est[key]=dict(boat=a,prob=pred[a])
    return est

def merge(previous,origin,next_rule):
    extra=set(previous)-set(origin)
    assert len(extra)<=1 and previous[:-1]==origin[:-1]
    assert next_rule[:-1]==previous[:-1]
    conflict=bool(extra and not extra.issubset(next_rule))
    prior=previous if conflict else next_rule
    both=previous[:-2]+[previous[-1],next_rule[-1]] if conflict else next_rule
    assert len(both)==len(set(both))==len(previous) and extra.issubset(both)
    return conflict,prior,both

def alternatives(p,f):
    read=sweep(f)
    assert read["personal"]["boat"]==p["best"]
    node=f["rows"][p["best"]]
    support=bool(f["card"] and node["min_gap"]>=.02 and
          max(node["moves"]["player"],key=node["moves"]["player"].get)==M)
    z=p["picks"]
    for suffix in ("","2"):
        old,base,alt=[z[m+suffix] for m in ("original","base","article")]
        cross,protected,both=merge(base,old,alt)
        z["protect"+suffix]=protected
        z["both"+suffix]=both
        z["agree"+suffix]=protected if support else base
        p["cross"+suffix]=cross
    p["reads"]=read
    p["support"]=support

def freeze_csv(inputs,choices,f,schedule):
    assert digest({d:v for d,v in choices.items() if d<=LAST})==PARENT
    head=["日付","場","R","予想時刻JST","締切何分前","選手情報","15分前オッズ","進入根拠","予測進入順",
          "イン艇","イン1着％","比較対象艇","先行判定","内隣より早い秒","内側最速より早い秒",
          "全内艇にST先行％","まくり候補","候補コース","同コース出走履歴","同コース勝ち履歴",
          "候補1着％","勝った場合のまくり％","まくり勝ち％","10％以上","前回と競合3連単","前回と競合2連単",*LABELS]
    files=defaultdict(list)
    percent=lambda x:round(x*100,3)
    for d,day in sorted(choices.items()):
        for k in sorted(schedule[d]):
            tab=files[part(d)]
            names=identity(d,k)
            if k not in day:
                tab.append(names+["事前入力欠測"]+[""]*(len(head)-4))
                continue
            a=day[k]
            frame=f[d][k]
            x=inputs[d][k]["x"]
            alternatives(a,frame)
            b=a["best"]
            r=frame["rows"][b]
            focal=a["focal"]
            sub=frame["rows"].get(focal)
            tab.append(names+[datetime.fromtimestamp(x["at"],JST).strftime("%H:%M"),x["m"],
                int(frame["card"]),int(frame["market"]),"展示" if frame["ex"] else "枠なり仮定",
                a["line"],a["inside"],percent(frame["rows"][a["inside"]]["win"]),focal,
                SCENARIOS[a["field"]] if frame["card"] else "選手情報欠測",
                sub["adj"] if sub else "",sub["min_gap"] if sub else "",percent(sub["clear"]) if sub else "",
                b,r["c"],r["runs"] if r["card"] else "",r["past"] if r["card"] else "",
                percent(r["win"]),percent(r["moves"]["player"][M]),percent(priority(r)),int(a["hot"]),
                int(a["cross"]),int(a["cross2"])]+[ticket_list(a["picks"][m]) for m in TAGS])
    write_gz(OUT/"decisions.json.gz",choices)
    return {s:csv_write(OUT/(s+"-forecasts.csv"),head,g) for s,g in files.items()}

def attach(g,choices,f,truth):
    tab=[]
    for r in g:
        d,k=r["day"],r["key"]
        p=choices[d][k]
        r["cross"],r["cross2"]=p["cross"],p["cross2"]
        n=f[d][k]["rows"][p["best"]]
        r["attack_course"]=n["c"]
        r["history"]="missing" if not r["card"] else "same" if n["past"] else "other"
        r["pred"]=p["reads"]
        r["pick_win"]=r["w"][0]==p["best"]
        r["sweep"]={m:int(q["boat"]==r["w"][0] and r["style"]==M) for m,q in p["reads"].items()}
        r["outcome"]="sweep" if r["sweep"]["personal"] else "head" if r["pick_win"] else "inside" if r["inside"] else "other"
        y=truth[d][k]
        tab.append(identity(d,k)+[r["w"],y["style"],y["pay"],y["pay2"],r["sweep"]["personal"],int(r["inside"])]+
            [x for m in TAGS for x in r["plans"][m][3:5]])
    return csv_write(OUT/(part(g[0]["day"])+"-results.csv"),["日付","場","R","確定着順","決まり手",
        "3連単払戻","2連単払戻","まくり勝ちの艇一致","想定イン艇1着"]+
        [label+v for label in LABELS for v in ("的中払戻","返還")],tab)

def attribution(g):
    def read(group):
        def layer(m):
            a=[r for r in group if r["pred"][m]["prob"]>=.10]
            return [sum(r["sweep"][m] for r in group),len(a),sum(r["sweep"][m] for r in a)]
        return dict(n=len(group),**{m:layer(m) for m in group[0]["pred"]})
    out=dict(all=read(g))
    for key in ("card","history","period","book"):
        out[key]=by(g,lambda r:r[key],read)
    for base in ("previous","fixedwin","venue","st"):
        h=[r for r in g if r["pred"][base]["boat"]!=r["pred"]["personal"]["boat"]]
        out["vs_"+base]=[len(h),sum(r["sweep"][base] for r in h),sum(r["sweep"]["personal"] for r in h)]
    return out

def review(g,choices):
    out=dict(attribution=attribution(g))
    for m in TAGS:
        a=details(g,m)
        a["stress"]=stress(g,m)
        out[m]=a
    def tiny(h):
        return {m:compact(h,m) for m in ("article","protect","both","article2","protect2","both2")}
    def diag(h):
        return [len(h),sum(r["hot"] for r in h),sum(r["sweep"]["personal"] and r["hot"] for r in h),
                sum(r["pick_win"] and r["hot"] for r in h),sum(r["inside"] and r["hot"] for r in h)]
    out["high"]=diag(g)
    for field in ("period","venue","book","band","field","history","attack_course"):
        out["by_"+field]=by(g,lambda r:r[field],tiny)
    out["hot_course"]=by([r for r in g if r["hot"]],lambda r:r["attack_course"],diag)
    out["hot_venue"]=by(g,lambda r:r["venue"],diag)
    out["predict"]=by([r for r in g if r["hot"]],lambda r:r["outcome"],tiny)
    out["flips"]=[]
    for m in ("","2"):
        clash=[r for r in g if r["cross"+m]]
        out["conflict"+m]=tiny(clash)
        out["compare"+m]=paired(g,"article"+m,"protect"+m)
        for r in g:
            _,a,rf,b,rr,_=r["plans"]["protect"+m]
            if bool(a)==bool(b):
                continue
            d,k=r["day"],r["key"]
            z=choices[d][k]["picks"]
            out["flips"].append([d,k,m or "3",r["attack_course"],z["base"+m][-1],z["protect"+m][-1],
                                 r["w"],r["style"],b+rr-a-rf])
    return out

def run():
    inputs,truth,f,choices,pairs,log=make()
    csv=freeze_csv(inputs,choices,f,truth)
    rows,focus,stats=collect(inputs,truth,f,choices)
    report=dict(revision=os.environ.get("GITHUB_SHA"),parent=PARENT,ledger=digest(choices),forecasts=csv,
                coverage=stats,results={})
    for s,g in rows.items():
        report["results"][s]=attach(g,choices,f,truth)
        report[s]=review(g,choices)
    a=report["archive"]
    assert (a["article"]["gain"],a["article2"]["gain"],a["high"][2])==(3710,-440,122)
    assert csv["archive"]["rows"]==3648 and report["results"]["archive"]["rows"]==3540
    write_gz(OUT/"scored.json.gz",rows)
    (OUT/"review.json").write_bytes(encode(report))
    publish(report)
    print("REP complete true")

if __name__=="__main__":
    run()
