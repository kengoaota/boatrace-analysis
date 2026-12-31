"""Second exploratory pass. Prediction of the start duel is checked separately from its outcome."""
from collections import Counter,defaultdict
from x20_turn_model import E,S,M,Z,method
from x20_scene_focus import details
from x20_replay_cash import settle

def trace(p,branch,odds):
    line,t = p["line"],p["start"]
    a = p["counter"]
    i = a["course"]-1
    diff = round(t[i-1]-t[i],4)
    outer = line[i+1] if i<5 else None
    case = "normal"
    b = a
    if p["ex"] and i>=2 and diff<=-.010 and round(t[i-2]-t[i-1],4)>=.025:
        # The neighbour could attack before the initially predicted mover.
        b = branch((line[i-1],M))
        case = "inner"
    elif p["ex"] and i>=2 and a["move"]==M and diff<=-.010:
        b = branch((line[i],Z))
        case = "slot"
    elif p["ex"] and i==1 and diff>=.025 and a["move"]==S:
        b = branch((line[i],M))
        case = "sweep2"
    slot = "unknown" if not p["ex"] else "ahead" if diff>=.020 else "behind" if diff<=-.020 else "close"
    market = None
    if odds:
        w = Counter()
        for k,v in odds.items():
            w[k[0]] += v
        market = max(sorted(line[1:]),key=w.get)
    # Select two paths before looking at outcomes. First compare with
    # unconstrained top two paths, then require a specific follower.
    def guided(actor,pin):
        x,j = actor["boat"],actor["course"]
        if actor["move"]==M and j==6 and pin:
            return None
        follower = line[j] if actor["move"]==M and j<6 else line[0]
        if not pin:
            return actor["follow"][:2]
        pool = ["".join((x,follower,h)) for h in line if h not in (x,follower)]
        return sorted(pool,key=lambda k:(-odds[k] if odds else 0,
                      actor["follow"].index(k) if k in actor["follow"] else 10,k))[:2]
    def replace(src,choices,n):
        if p["group"]=="strong" or not choices:
            return src
        return list(dict.fromkeys(src[:n-len(choices)]+choices+src))[:n]
    base,pairs = p["turn"]
    target = guided(a,True)
    paired = replace(pairs,[target[0][:2]] if target else None,5)
    # Current line is only a hypothesis. Display the two nearest neighbours.
    return dict(slot=slot,delta=diff,outer=outer,case=case,alternative=b,
                market=market,target=target,guarded=replace(base,guided(b,False),8),
                forced=replace(base,target,8),pair=paired,
                band="high" if p["escape"]>=.6 else "mid" if p["escape"]>=.4 else "low")


def display(p):
    a,z = p["counter"],p["trace"]
    b,inside = z["alternative"],p["inside"]
    i = a["course"]-1
    lead = p["leader"]
    def title(t):
        return t["boat"]+"号艇の"+t["move"]
    def follow(t):
        return "、".join("-".join(k) for k in t["follow"][:2])
    reason = {
        "inner":"すぐ内の艇が先に出て、さらに内側をまくる可能性もある。",
        "slot":"内の艇が先行すれば、まくり差しに切り替わる可能性もある。",
        "sweep2":"2コースがインより先行してまくる可能性もある。",
        "normal":""}[z["case"]]
    duel = ""
    if p["ex"] or p["card"]:
        duel = f'推定STは{a["inside"]}号艇が{p["start"][i-1]:.3f}秒、{a["boat"]}号艇が{p["start"][i]:.3f}秒。'
        if p["ex"]:
            duel += f'展示タイムは順に{p["time"][i-1]/100:.2f}秒、{p["time"][i]/100:.2f}秒。'
    out = dict(進入=("展示順" if p["ex"] else "展示なし・枠なり仮定")+p["line"],
               有力=title(lead),攻防=duel or "選手と展示の情報が不足し、スタート差は保留。",
               逃げ筋=title(inside)+"なら"+follow(inside),崩れ筋=title(a)+"なら"+follow(a))
    if reason:
        out["別仮説"]=reason+title(b)+"なら"+follow(b)
    return out


def event(d,k,p,y):
    a,z = p["counter"],p["trace"]
    w,s,r = y["w"],method(y["style"]),y["racers"]
    b = z["alternative"]
    inside = p["line"][0]
    current,other = a["boat"],a["inside"]
    rank = None
    if r and not y["refund"] and p["ex"]:
        rank = r[other][2]-r[current][2]
    def right(t):
        return t["boat"]==w[0] and s==t["move"]
    first = w[0]==current
    good = right(a)
    outside = z["outer"]
    plans = {}
    for key,ref,alt in (("wall",p["hedge"],z["guarded"]),("pin",p["hedge"],z["forced"]),
                        ("pair",p["turn"][1],z["pair"])):
        e = dict(y,day=d,v=k[:2])
        x,t = settle(e,ref),settle(e,alt)
        assert x[2]==t[2]
        plans[key] = (x[2],x[4],x[5],t[4],t[5],set(ref)!=set(alt))
    return dict(day=d,venue=k[:2],plans=plans,case=z["case"],slot=z["slot"],move=a["move"],
                course=a["course"],attack=current+str(a["move"]),rated=rank is not None,
                early=rank is not None and rank>0,tie=rank==0,noescape=s!=E,good=good,alt=right(b),
                matched=bool(r) and p["ex"] and all(r[l][1]==n for n,l in enumerate(p["line"],1)),
                correct=first,other=w[0]==b["boat"],inner=w[0]==other,
                move1=w[0]==inside and s==E,hasmarket=bool(z["market"]),market=z["market"]==w[0],
                normal=w[0]=="2",inside=good and w[1]==inside,outside=good and w[1]==outside,
                possible=good and bool(outside),sweep=first and s==M,slotin=first and s==Z,
                pay3000=y["pay"]>=3000,full=p["ex"] and p["card"] and p["market"])


def analyze(g):
    def by(rows,f,fn):
        x = defaultdict(list)
        for r in rows:
            x[str(f(r))].append(r)
        return {k:fn(v) for k,v in sorted(x.items())}
    def summary(rows):
        counts = Counter(n=len(rows))
        for r in rows:
            counts.update(k for k,v in r.items() if v is True)
        return counts
    def tiny(rows):
        s = summary(rows)
        return [s[k] for k in ("n","rated","early","tie","correct","inner","good","alt","sweep","slotin")]
    def price(rows):
        s = summary(rows)
        return [s[k] for k in ("n","correct","market","normal","good","alt")]
    def follow(rows):
        s = summary(rows)
        return [s[k] for k in ("n","good","inside","possible","outside")]
    def condensed(rows):
        s = summary(rows)
        return [s[k] for k in ("n","good","alt","correct","other")]
    return dict(count=summary(g),cases=by(g,lambda r:r["case"],tiny),
                gap=by(g,lambda r:r["slot"],tiny),
                gap_same=by([r for r in g if r["matched"]],lambda r:r["slot"],tiny),
                follower=by(g,lambda r:r["move"],follow),
                pricing=by([r for r in g if r["hasmarket"]],lambda r:"noescape" if r["noescape"] else "escape",price),
                changes=by([r for r in g if r["case"]!="normal"],lambda r:r["day"]<="2026-12-19",condensed),
                complete=by(g,lambda r:r["full"],condensed),
                period=by(g,lambda r:r["day"]<="2026-12-19",condensed),
                payout=by(g,lambda r:r["pay3000"],condensed),
                wall=details(g,"wall"),pin=details(g,"pin"),pair=details(g,"pair"))
