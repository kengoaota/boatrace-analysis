"""Convert source articles into testable, pre-race alternatives on the same slate."""
from collections import Counter,defaultdict
from datetime import date,datetime,timedelta
from math import isfinite
from x20_scene_rules import ORDERS,LANES
from x20_turn_model import History,E,S,M,Z,norm,method
from x20_runner_source import check
from x20_scene_source import digest,FIRST

TRI = ("base","alert","fast","x8","four","six","always_out","always_in","split",
       "same_head","guard","context","smooth")
PAIR = ("base2","two2","split2")
SPECIAL = {"02","08","01","22"}

class Past(History):
    def __init__(self):
        super().__init__()
        self.recent = defaultdict(list)
        self.trails = defaultdict(Counter)

    def update(self,d,v,y):
        if not y.get("racers") or not y.get("w") or y.get("refund"):
            return
        self.add(v,y)
        for a,(pid,c,s) in y["racers"].items():
            self.recent[pid,v].append((d,s))
        a,b,c = (y["racers"][k][1] for k in y["w"])
        if a not in (2,3,4,5):
            return
        for k in ("*",v):
            for s in (method(y["style"]),"all"):
                self.trails[k,a,s][b,c] += 1

    def trail_ratio(self,v,a,b,c,sty):
        # How much more common is this route after a specific move than in all wins
        # from the same course? Pool venue evidence towards national estimates.
        def rate(place,s,base,pseudo):
            n = self.trails[place,a,s]
            return (n[b,c]+pseudo*base)/(sum(n.values())+pseudo)
        common = rate("*","all",.05,80)
        specific = rate("*",sty,common,45)
        return rate(v,sty,specific,70)/rate(v,"all",common,95)

def signs(d,v,r,h):
    p,x = r["p"],r["x"]
    ex,card = x["ex"],x["entry"]
    line = p["line"]
    if not ex:
        return []
    def getrank(a,c):
        if not card:
            return None
        z = h.st[card[a][0],c]
        return z["total"]/z["n"] if z["n"]>=2 else None
    times = {a:ex[a][0] for a in line}
    since = (date.fromisoformat(d)-timedelta(days=4)).isoformat()
    rows = []
    for idx in range(1,5):
        a = line[idx]
        inner,out = line[idx-1],line[idx+1]
        t = times[inner]-times[a]
        stat,neighbor = getrank(a,idx+1),getrank(inner,idx)
        lead = neighbor-stat if stat is not None and neighbor is not None else None
        alert = lead is not None and lead>=.50-1e-9 and t>=10
        fast = times[a]==min(times.values()) and t>=15
        pid = card[a][0] if card else None
        recent = [x for day,x in h.recent[pid,v] if since<=day<d]
        avg = sum(recent)/len(recent) if len(recent)>=2 else None
        history = h.styles[pid,idx+1]
        habit = stat is not None and history[M]>history[S] and history[M]>history[Z]
        style = {s:p["probabilities"].get(a+s,0.) for s in (M,S,Z)}
        pred = max(style,key=style.get)
        stgap = round(p["start"][idx-1]-p["start"][idx],4)
        rows.append(dict(boat=a,c=idx+1,neighbor=inner,out=out,margin=t,
                         lead=round(lead,4) if lead is not None else None,alert=alert,fast=fast,
                         proxy=bool(fast and avg is not None and avg<=2.5 and habit),
                         recent=round(avg,4) if avg is not None else None,habit=habit,
                         predicted=pred,move=M if alert or fast else pred,stgap=stgap,
                         sweep=style[M],mass=max(style.values()),mix=norm(style)))
    return rows

def tilt(x):
    ex = x["ex"]
    if not ex:
        return False
    try:
        return float(str(ex["6"][2]).replace("−","-"))==-.5 and sum(t[0]<ex["6"][0] for t in ex.values())<3
    except (ValueError,TypeError):
        return False

def splice(base,items,n):
    return list(dict.fromkeys(base[:-n]+items+base))[:len(base)]

def pick(d,v,r,h):
    p,x,pr = r["p"],r["x"],r["dist"]
    line = p["line"]
    inn = line[0]
    base = r["ref"]
    base2 = r["s"]["picks"]["segment2"]
    z = {name:base[:] for name in TRI}
    z.update({name:base2[:] for name in PAIR})
    def top(condition,weights=pr):
        return sorted((k for k in ORDERS if condition(k)),key=lambda k:(-weights[k],k))
    def prefix(a,b):
        return top(lambda k:k[:2]==a+b)
    def route(row,style,outer_only=False):
        a,b = row["boat"],row["out"]
        second = b if style==M else inn
        # One attacked-win ticket, one inside-win ticket. Preserve 6 bets.
        return [prefix(a,second)[0],prefix(inn,b if style==M or outer_only else a)[0]]
    def winner_limit(row,strong=False):
        a,b = row["boat"],row["out"]
        if row["move"]==M:
            if row["c"]==4:
                fits = top(lambda k:k[0]==a and b in k[1:])
            elif row["c"]==2:
                fits = top(lambda k:k[0]==a and k[1]!=inn)
            else:
                fits = prefix(a,b)
        else:
            fits = prefix(a,inn)
        pool = [k for k in base if k[0]==a]
        if not pool or set(pool).intersection(fits):
            return base[:]
        drop = min(pool,key=lambda k:(pr[k],k))
        add = fits[0]
        if strong and pr[add]<.75*pr[drop]:
            return base[:]
        return [add if t==drop else t for t in base]

    rows = signs(d,v,r,h)
    def first(entries,metric):
        return max(entries,key=lambda s:(s[metric],-s["c"]),default=None)
    attack = first([s for s in rows if s["alert"] or s["fast"]],"sweep")
    alt = next((s for s in rows if s["boat"]==p["counter"]["boat"]),None)
    chosen = attack or alt
    for field in ("alert","fast"):
        ix = first([s for s in rows if s[field]],"sweep")
        if ix:
            z[field] = splice(base,route(ix,M),2)
    on6 = tilt(x)
    if on6 and inn!="6":
        extras = top(lambda k:k[0] in line[:2] and k[2]=="6")
        z["six"] = splice(base,extras,2)
    two = bool(rows and rows[0]["move"]==M and rows[0]["boat"]=="2" and inn=="1")
    if two:
        z["two2"] = splice(base2,["2"+a for a in line[2:]],4)
    four = bool(rows and rows[2]["move"]==M and line[3:5]=="45")
    if four:
        z["four"] = top(lambda k:k[0]=="4" and "5" in k[1:])
    def backed(c):
        if not rows:
            return False
        s = rows[c-2]
        times = [vals[0] for vals in x["ex"].values()]
        fast = sum(u<x["ex"][s["boat"]][0] for u in times)<2
        return bool(fast and s["stgap"]>=.02 and (s["habit"] or s["alert"] or s["fast"]))
    sea = p["sea"]
    rough = bool(sea and (sea[0]>=5 or sea[1]>=5))
    if chosen:
        a,b = chosen["boat"],chosen["out"]
        z["x8"] = top(lambda k:k[0] in (inn,a) and k[1] in (inn,a,b))[:8]
        z["always_out"] = splice(base,route(chosen,M),2)
        z["always_in"] = splice(base,route(chosen,S),2)
        z["split"] = splice(base,route(chosen,chosen["move"]),2)
        z["split2"] = splice(base2,[a+(b if chosen["move"]==M else inn)],1)
        z["same_head"] = winner_limit(chosen)
        z["guard"] = winner_limit(chosen,True)
        # Two independent signs to trigger a sweep. Missing weather cannot confirm calm.
        backing = (attack or chosen["habit"] or
                   (chosen["stgap"]>=.020 and chosen["margin"]>=0))
        if not rough and sea and chosen["move"]==M and backing:
            z["context"] = z["split"]
        elif chosen["move"] in (S,Z) and not rough:
            z["context"] = z["guard"]
        # Alternative: reweight a single outside head, never force it onto the ticket.
        pool = [t for t in base if t[0]==a]
        if pool:
            mixed = dict(chosen["mix"])
            if attack:
                mixed = norm({s:m*(2 if s==M else 1) for s,m in mixed.items()})
            def value(t):
                i,j = line.index(t[1])+1,line.index(t[2])+1
                return pr[t]*sum(m*h.trail_ratio(v,chosen["c"],i,j,s) for s,m in mixed.items())
            q = sorted((t for t in ORDERS if t[0]==a),key=lambda t:(-value(t),t))[:len(pool)]
            seq = iter(q)
            z["smooth"] = [next(seq) if t[0]==a else t for t in base]
    for name,t in z.items():
        if name in TRI:
            check(t)
        else:
            assert len(set(t))==len(t)==5 and all(len(u)==len(set(u))==2 for u in t)
        if name in ("same_head","guard","smooth"):
            assert Counter(k[0] for k in t)==Counter(k[0] for k in base)
    return dict(picks=z,axis=chosen,rows=rows,rule="strong" if attack else "rank" if chosen else "none",
                line=line,ex=bool(x["ex"]),book=bool(x["book"]),rough=rough,weather=bool(sea),
                a10=any(s["alert"] for s in rows),a15=any(s["fast"] for s in rows),
                usable=any(s["lead"] is not None for s in rows),proxy=any(s["proxy"] for s in rows),
                two=two,four=four,two_plus=two and backed(2),four_plus=four and backed(4),
                tilt=on6,featured=v in SPECIAL)

def freeze(inputs,truth):
    h = Past()
    pending,led,audit = [],{},{}
    for d,day in sorted(truth.items()):
        cutoff = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later = []
        for earlier,k,y in pending:
            if earlier<d and y["known"]<cutoff:
                h.update(earlier,k[:2],y)
            else:
                later.append((earlier,k,y))
        pending = later
        if d>=FIRST:
            led[d]={k:pick(d,k[:2],r,h) for k,r in sorted(inputs[d].items())}
            audit[d]=dict(history=h.n,ledger=digest(led[d]))
        for k,y in sorted(day.items()):
            if y.get("known") and y.get("w") and not y.get("refund"):
                pending.append((d,k,y))
    return led,audit
