"""Second exploratory pass. Recalibrate the predicted inside win and rank one challenger."""
from collections import Counter
from datetime import datetime
from math import log
from x20_order_choice import Choice
from x20_order_rules import ordered,marginal,expand,reverse,keep_pairs
from x20_scene_source import digest
from x20_turn_model import E,S,M,Z,method,clip

def band(prob):
    return "strong" if prob>=.60 else "mixed" if prob>=.40 else "open"

def odds(p):
    x = min(.999,max(.001,p))
    return log(x/(1-x))

def frames(p,plain):
    inside = p["line"][0]
    head = marginal(plain,1)
    q = p["probabilities"]
    qhead = marginal(q,1)
    esc = p["escape"]
    missing = float(not p["market"])
    v = (1.,clip(odds(esc),2.),missing,float(not p["card"]),float(not p["ex"]),
         clip(odds(head[inside])-odds(qhead[inside]),1.5))
    binary = {True:(esc,v),False:(1.-esc,(0.,)*len(v))}
    alt = {}
    for k,z in sorted(q.items()):
        a,move = k[0],k[1:]
        if a==inside or move not in (S,M,Z) or z<=0:
            continue
        i = p["line"].index(a)
        gap = clip((p["start"][i-1]-p["start"][i])/.04,1.5)
        speed = clip((p["time"][i-1]-p["time"][i])/12,1.5) if p["ex"] else 0.
        feature = (float(move==M),float(move==S),float(i==1),float(i>=4),float(i==2),
                   clip(log(z/qhead[a]),2),clip(log(qhead[a]*6),2),gap,speed,
                   gap*(move==M),speed*(move==M),gap*(move==S),
                   clip(log(head[a]/qhead[a]),1.5),float(i==1)*missing)
        alt[k] = (z,feature)
    return binary,alt

def distribute(t,prob,opp,old):
    if band(prob)=="strong":
        return keep_pairs(old, t),"third"
    base = ordered(t)[:8]
    if band(prob)=="open":
        return expand(base,t,2),"extra_head"
    cand = reverse(base,t)
    if cand[-1][0]==opp[0] and t[cand[-1]]>=.55*t[base[-1]]:
        return cand,"reverse"
    return base,"rank"

def decide(p,s,dist,models):
    plain,move = dist
    binary,alt = frames(p,plain)
    pr = models[0].prob(binary)[True]
    altprob = models[1].prob(alt)
    other = ordered(altprob)[0]
    orig = p["counter"]["boat"]+p["counter"]["move"]
    a = s["picks"]
    if s["market"]:
        segment = a["switch"]
        segment2 = a["base2"]
        calibrated,act = distribute(move,pr,other,a["base"])
        core,_ = distribute(plain,p["escape"],orig,a["base"])
        rule = s["action"]
    else:
        segment = calibrated = core = a["plain"]
        segment2 = a["plain2"]
        rule = act = "no_book"
    picks = dict(segment=segment,segment2=segment2,calibrated=calibrated,core=core)
    for name,t in picks.items():
        assert len(set(t))==len(t)==(5 if name=="segment2" else 8)
    return dict(escape=round(pr,7),attack=other,group=band(pr),rule=rule,calrule=act,
                picks=picks), (binary,alt)

def adjust(locked,ref,dist,truth):
    models = [Choice(6,30.),Choice(14,65.)]
    pending,ledger,audit = [],{},{}
    for d,day in sorted(locked.items()):
        dawn = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later = []
        for prev,when,inside,action,features in pending:
            if prev>=d or when>=dawn:
                later.append((prev,when,inside,action,features))
                continue
            binary,alt = features
            models[0].add(binary,action==inside+E)
            if action in alt:
                models[1].add(alt,action)
        pending = later
        for m in models:
            m.finish()
        ledger[d] = {}
        saved = {}
        for k,p in sorted(day.items()):
            ledger[d][k],saved[k] = decide(p,ref[d][k],dist[d,k],models)
        audit[d] = dict(escape_fit=models[0].n,challenger_fit=models[1].n,
                        weights=digest([m.beta for m in models]),ledger=digest(ledger[d]))
        for k,x in saved.items():
            y = truth[d][k]
            if y.get("known") and not y.get("refund") and y.get("w") and y.get("style"):
                pending.append((d,y["known"],day[k]["line"][0],y["w"][0]+method(y["style"]),x))
    return ledger,audit
