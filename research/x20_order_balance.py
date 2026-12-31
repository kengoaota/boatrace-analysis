"""Fixed-slot checks for over-replacing inside tickets. No live operations."""
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
from pathlib import Path
from hashlib import sha256
import csv

from x20_scene_source import LAST,digest,encode
from x20_scene_rules import VENUES
from x20_turn_model import E,method
from x20_order_ledger import by,write_gz,OUT
from x20_order_study import compact,paired,part
from x20_scene_focus import details
from x20_replay_cash import settle

PREVIOUS = "6312a8f08c20d970c22b2dcd206076a9e40cc9827049440728dcab8f1e224a92"
NAMES = ("retain","veto","rise")
LEVEL = {"strong":2,"mixed":1,"open":0}
LABEL = {"strong":"逃げ優勢","mixed":"競合","open":"イン崩れ警戒"}
RULE = {"third":"1・2着を維持","rank":"条件付き順位","reverse":"逆転候補を確認",
        "extra_head":"別の1着候補を追加","no_book":"15分前欠測・選手と場の成績等を使用"}
JST = timezone(timedelta(hours=9))

def retain(old,new,inside,prob):
    if prob<.50:
        return new[:]
    out = new[:]
    for t in old[:-2]:
        if t[0]==inside and t not in new:
            diff = [z for z in new if z not in old]
            outer = [z for z in diff if z[0]!=inside]
            out[out.index((outer or diff)[-1])] = t
            break
    assert len(out)==len(set(out))==len(old)==len(new)
    return out

def protect(p,s):
    out = {}
    for i,f in enumerate(("", "2")):
        base,new = p["turn"][i],s["picks"]["segment"+f]
        out["retain"+f] = retain(base,new,p["line"][0],s["escape"])
        out["veto"+f] = base if s["group"]=="strong" else new
        out["rise"+f] = base if LEVEL[s["group"]]>LEVEL[p["group"]] else new
    return out

def align(g):
    """Retrospective only. Equal numbers of alerts per day. Never used in predictions."""
    counts = defaultdict(Counter)
    groups = defaultdict(list)
    for r in g:
        if r["known"]:
            groups[r["day"]].append(r)
    for day,rows in groups.items():
        for field in ("group","calgroup"):
            n = sum(r[field]=="open" for r in rows)
            c = counts[field]
            c["n"] += n
            rank = {k:sorted(rows,key=lambda r:(r[k],r["key"]))[:n] for k in ("old","new")}
            for key,subset in rank.items():
                c[key] += sum(not r["target"] for r in subset)
                c[key+"_noescape"] += sum(r["other"] for r in subset)
            c["overlap"] += len({r["key"] for r in rank["old"]}&{r["key"] for r in rank["new"]})
    return counts

def csv_write(path,header,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        w = csv.writer(handle)
        w.writerow(header)
        for row in rows:
            assert len(row)==len(header)
            w.writerow(row)
    with path.open(encoding="utf-8-sig",newline="") as handle:
        assert sum(1 for row in csv.reader(handle))==1+len(rows)
    return dict(rows=len(rows),sha256=sha256(path.read_bytes()).hexdigest())

def ticket_list(seq):
    return "　".join(seq)

def before(data,locked,ledger):
    assert digest({d:day for d,day in ledger.items() if d<=LAST})==PREVIOUS
    policies = {}
    table = defaultdict(list)
    for d,day in sorted(ledger.items()):
        policies[d] = {}
        for k in sorted(data[d]):
            v = VENUES[int(k[:2])-1]
            row = [d,v,str(int(k[-2:]))+"R"]
            if k not in day:
                table[part(d)].append(row+["入力欠測"]+[""]*14)
                continue
            p,s = locked[d][k],day[k]
            x = data[d][k][0]
            policies[d][k] = protect(p,s)
            a = p["counter"]
            i = a["course"]-1
            delta = round(p["start"][i-1]-p["start"][i],4) if p["ex"] or p["card"] else ""
            stamp = datetime.fromtimestamp(x["at"],JST).strftime("%H:%M")
            table[part(d)].append(row+[stamp,p["m"],"あり" if p["market"] else "なし",
                "展示" if p["ex"] else "枠なり仮定",p["line"],LABEL[p["group"]],p["escape"],
                s["escape"],a["boat"]+a["move"],delta,s["attack"],RULE[s["rule"]],
                ticket_list(s["picks"]["segment2"]),ticket_list(s["picks"]["segment"]),
                ticket_list(p["turn"][0])])
    header = ["日付","会場","R","予測基準時刻","締切前（分）","15分前オッズ","進入根拠","想定進入",
              "配分判定","逃げスコア","補正後の逃げ推定","崩れ筋","推定ST差・内隣より早いと正（秒）",
              "再推定した崩れ筋","3連単の配分","研究2連単5点","研究3連単8点","比較元3連単8点"]
    info = {}
    for name,t in table.items():
        info[name] = csv_write(OUT/(name+"-forecasts.csv"),header,t)
    write_gz(OUT/"protection-ledger.json.gz",policies)
    return policies,info

def after(rows,truth,policies):
    info = {}
    for name,g in rows.items():
        data = []
        for r in g:
            d,k = r["day"],r["key"]
            y = truth[d][k]
            e = dict(y,day=d,v=k[:2])
            r["sets"] = dict(r["sets"])
            for key,t in policies[d][k].items():
                base = r["sets"]["base2" if key.endswith("2") else "base"]
                a,b = settle(e,base),settle(e,t)
                assert a[2]==b[2]
                r["plans"][key] = (a[2],a[4],a[5],b[4],b[5],set(t)!=set(base))
                r["sets"][key] = sorted(t)
            line = [d,VENUES[int(k[:2])-1],str(int(k[3:]))+"R",y["w"],method(y.get("style")),
                    y["pay2"],y["pay"]]
            for m in ("segment2","segment"):
                _,x,xx,z,zz,_ = r["plans"][m]
                line.extend([int(x>0),int(z>0),z,zz,z+zz-x-xx])
            data.append(line)
        labels = ["日付","会場","R","着順","決まり手区分","2連単払戻","3連単払戻"]
        for typ in ("2連単","3連単"):
            labels.extend(typ+"・"+z for z in ("元の的中","新しい的中","払戻額","返還","差額"))
        info[name] = csv_write(OUT/(name+"-graded.csv"),labels,data)
    return info

def summary(g):
    out = dict(equal=align(g))
    for f in ("","2"):
        ref = "segment"+f
        for name in NAMES:
            k = name+f
            a = details(g,k)
            b = paired(g,ref,k)
            a["vs_segment"] = {j:b[j] for j in ("won","lost","changed","gain","day","venue")}
            a["by_technique"] = by(g,lambda r:r["style"],lambda z:compact(z,k))
            a["by_time"] = by(g,lambda r:r["windup"],lambda z:compact(z,k))
            out[k] = a
    return out
