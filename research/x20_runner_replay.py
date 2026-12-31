"""Audit transitions independently of cash. Provide separate forecast and settlement CSVs."""
from collections import defaultdict,Counter
from datetime import datetime
from pathlib import Path
import os
from x20_order_balance import csv_write,ticket_list,JST
from x20_order_study import paired,compact,part
from x20_order_ledger import write_gz,by
from x20_scene_source import LAST,digest,encode
from x20_scene_rules import VENUES
from x20_runner_source import source,status,OUT,publish,flip
from x20_runner_gate import save,LABELS
from x20_runner_study import BASE,event,diagnostics
from x20_runner_model import FEATURES
from x20_replay_cash import settle

PARENT = "2c95a3637c4c542066a8b8c8af9891e114aab9c3f96d2c81ec5bf725ce415a55"
MAIN = "inside"
TEXT = {"absent":"両方なし","right":"正順だけ","flipped":"逆順だけ","both":"両順"}
MODE = {"strong":"逃げ優勢","mixed":"競合","open":"イン崩れ警戒"}

def identity(d,k):
    return [d,VENUES[int(k[:2])-1],str(int(k[3:]))+"R"]

def forecast_export(inputs,locked,schedule):
    cols = ["日付","場","R","予測基準時刻","締切何分前","進入根拠","進入順","元の区分","15分前オッズ",
            "イン限定の処理","残す組","加える組","外す組","加える組の条件付き割合","加える組と外す組の予測確率比",
            "新規候補の15分前オッズ","外す候補の15分前オッズ","変更前8点","イン限定8点","全コース案8点"]
    result = defaultdict(list)
    for d,day in sorted(locked.items()):
        for k in sorted(schedule[d]):
            row = identity(d,k)
            if k not in day:
                result[part(d)].append(row+["入力欠測"]+[""]*(len(cols)-4))
                continue
            p = inputs[d][k]["p"]
            v = day[k]
            c = v["exchange"]
            tab = v["picks"]
            note = "両順を残す" if c else "イン以外の変更を保留" if v["choice"] else "変更条件なし"
            row.extend([datetime.fromtimestamp(inputs[d][k]["x"]["at"],JST).strftime("%H:%M"),
                        p["m"],"展示" if p["ex"] else "枠なり仮定",p["line"],MODE[p["group"]],
                        "あり" if p["market"] else "なし",note])
            row.extend([c["seed"],c["add"],c["drop"],round(c["close"],5),round(c["ratio"],5),
                        c["odds"],c["removed"]] if c else [""]*7)
            row.extend(ticket_list(tab[m]) for m in ("base",MAIN,"within"))
            result[part(d)].append(row)
    return {s:csv_write(OUT/(s+"-forecast.csv"),cols,q) for s,q in result.items()}

def grade_export(rows,truth):
    cols = ["日付","場","R","確定着順","決まり手","3連単払戻","変更前の並び","変更後の並び",
            "変更前的中","変更後的中","変更後払戻","変更後返還","仮想収支","変更前との差額"]
    a = []
    for r in rows:
        d,k = r["day"],r["key"]
        cost,x,rf,y,rr,_ = r["plans"][MAIN]
        a.append(identity(d,k)+[r["w"],r["style"],truth[d][k]["pay"],TEXT[r["flags"]["base"]],
                  TEXT[r["flags"][MAIN]],int(x>0),int(y>0),y,rr,y+rr-cost,y+rr-x-rf])
    return csv_write(OUT/(part(rows[0]["day"])+"-settlement.csv"),cols,a)

def collect(inputs,truth,old,locked):
    rows,coverage = defaultdict(list),defaultdict(Counter)
    for d,day in sorted(locked.items()):
        sec = part(d)
        c = coverage[sec]
        for k,y in sorted(truth[d].items()):
            c["scheduled"] += 1
            if k not in day:
                c["no_input"] += 1
                continue
            r = inputs[d][k]
            c["T"+str(r["p"]["m"])] += 1
            if not y.get("w"):
                c["no_result"] += 1
                continue
            c["scored"] += 1
            p = dict(old[d][k],picks=day[k]["picks"])
            row = event(d,k,r,p,y)
            row["sets"] = {m:sorted(t) for m,t in p["picks"].items()}
            row["exchange"] = day[k]["exchange"]
            row["nonstandard"] = r["p"]["line"]!="123456"
            row["m"] = r["p"]["m"]
            rows[sec].append(row)
    return rows,coverage

def example(g,inputs):
    # Date, venue and R order. Include losses and lost coverage.
    ans = {}
    for r in g:
        _,a,_,b,_,changed = r["plans"][MAIN]
        if not changed:
            continue
        kind = ("gain" if b and not a else "loss" if a and not b else
                "removed_reverse" if r["flags"]["base"]=="flipped" and r["flags"][MAIN]=="absent" else "")
        if not kind or kind in ans:
            continue
        d,k = r["day"],r["key"]
        p = inputs[d][k]["p"]
        ans[kind]=dict(d=d,k=k,result=r["w"],style=r["style"],pay=a+b,exchange=r["exchange"],
                       st=p["start"],times=p["time"],line=p["line"],group=p["group"])
    return ans

def compare(g):
    out = {k:diagnostics(g,k) for k in LABELS}
    for what in ("venue","day","style","mode","period","band","group","book","head","ex","input","nonstandard","m"):
        out["by_"+what] = by(g,lambda r:r[what],lambda h:{m:compact(h,m)
                            for m in (MAIN,"within","unfitted")})
    for m in (MAIN,"within","unfitted","twice"):
        out["change_"+m] = by(g,lambda r:r["flags"]["base"],lambda h:Counter(r["flags"][m] for r in h))
        out["clean_"+m] = compact([r for r in g if not r["refund"]],m)
    for a,b in (("within",MAIN),("unfitted",MAIN),("match","within")):
        out[a+"_to_"+b] = paired(g,a,b)
    changes = [r for r in g if r["exchange"]]
    out["changed"] = compact(changes,MAIN)
    out["outside_kept"] = compact([r for r in g if not r["exchange"]],MAIN)
    out["book_target"] = by(changes,lambda r:"missing" if not r["exchange"]["odds"] else "low"
                            if r["exchange"]["odds"]<20 else "mid" if r["exchange"]["odds"]<100 else "high",
                            lambda h:compact(h,MAIN))
    return out

def run():
    inputs,truth,audit = source()
    assert digest({d:{k:x["base"] for k,x in g.items()} for d,g in inputs.items() if d<=LAST})==BASE
    old,locked,aux,weights = save(inputs,truth,PARENT)
    OUT.mkdir(exist_ok=True)
    write_gz(OUT/"orders.json.gz",locked)
    write_gz(OUT/"fits.json.gz",dict(names=FEATURES,coefficients=weights))
    forecasts = forecast_export(inputs,locked,{d:sorted(truth[d]) for d in inputs})
    for d in aux:
        aux[d].update(before=audit[d]["before"],truth=audit[d]["truth"])
    rows,c = collect(inputs,truth,old,locked)
    out = dict(revision=os.environ.get("GITHUB_SHA"),baseline=BASE,parent=PARENT,ledger=digest(locked),
               audit=aux,coverage=c,forecasts=forecasts,settlements={})
    for sec,g in rows.items():
        assert c[sec]["scheduled"]==len(g)+c[sec]["no_input"]+c[sec]["no_result"]==forecasts[sec]["rows"]
        out["settlements"][sec] = grade_export(g,truth)
        out[sec] = compare(g)
        out[sec]["examples"] = example(g,inputs)
    ans = out["archive"]
    assert ans["base"]["alt"]["net"]==-664180 and ans["within"]["gain"]==25450
    assert ans[MAIN]["new_flips"]==0
    assert ans[MAIN]["won"]+ans["outside"]["won"]==ans["within"]["won"]
    assert ans[MAIN]["gain"]+ans["outside"]["gain"]==ans["within"]["gain"]
    write_gz(OUT/"scores.json.gz",rows)
    (OUT/"replay.json").write_bytes(encode(out))
    publish(out)
    print("REP complete true")

if __name__=="__main__":
    run()
