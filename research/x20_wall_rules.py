"""Frozen alternatives for projected starts. Each case has exactly 8 triples and 5 pairs."""
from collections import Counter,defaultdict
from datetime import datetime
from x20_order_rules import marginal,ordered
from x20_wall_model import M,S,Z,O,racers
from x20_article_rules import Past
from x20_scene_source import digest,FIRST
from x20_order_study import part

TRI=("base","original","near","clear","switch","out","route","guard","soft","plain","allmix","article","lead")
PAIR=("base2","original2","near2","clear2","switch2","out2","route2","guard2","soft2","plain2","allmix2","article2","lead2")
def priority(z,model="player"):
    return z["moves"][model][M]*z["win"]

def state(z):
    return "clear" if z["min_gap"]>=.02 else "blocked"

def candidates(f):
    return [a for a in f["line"][2:5] if f["card"] and f["rows"][a]["adj"]>=.02]

def match(data,forecasts):
    # One pair per race at most. Never use outcomes or payouts in the matching.
    groups=defaultdict(lambda:[[],[]])
    for d,day in sorted(forecasts.items()):
        for k,f in sorted(day.items()):
            for a in candidates(f):
                z=f["rows"][a]
                v=data[d][k]["x"]["entry"][a][4]
                groups[part(d),k[:2],z["c"]][int(state(z)=="clear")].append(((d,k,a),v,z))
    edges=[]
    for (s,v,c),(near,clear) in groups.items():
        for i,x,p in clear:
            for j,y,q in near:
                gap=abs(p["adj"]-q["adj"])
                if gap<=.01500001 and abs(x-y)<=1.000001:
                    edges.append((round(gap/.015+abs(x-y),6),i,j,s))
    pairs=defaultdict(list)
    used=set()
    for _,i,j,s in sorted(edges):
        if not (i[:2] in used or j[:2] in used):
            assert i[:2]!=j[:2]
            used.update((i[:2],j[:2]))
            pairs[s].append([i,j])
    return pairs

def change(base,new):
    return base if new in base else base[:-1]+[new]

def order_adjust(pr,forecast,h,v):
    # Reweight relations between followers, preserving every head's total probability.
    line,rows=forecast["line"],forecast["rows"]
    head=marginal(pr,1)
    revised={}
    for t,val in sorted(pr.items()):
        a,b,c=[line.index(x)+1 for x in t]
        ratio=1.
        if 2<=a<=5:
            mix=rows[t[0]]["moves"]["player"]
            ratio=sum(p*h.trail_ratio(v,a,b,c,s) for s,p in mix.items())
        revised[t]=val*ratio
    total=marginal(revised,1)
    return {t:p*head[t[0]]/total[t[0]] for t,p in revised.items()}

def choose(v,r,f,prev,h):
    row=f["rows"]
    line=f["line"]
    inside=line[0]
    dist=dict(sorted(r["dist"].items()))
    mix=order_adjust(dist,f,h,v)
    z={m:prev["only_i"][:] for m in TRI}
    z.update({m:prev["one2"][:] for m in PAIR})
    z["original"],z["original2"]=prev["base"][:],prev["base2"][:]
    cut=candidates(f)
    a=max(cut,key=lambda a:priority(row[a]),default=None)
    field=state(row[a]) if a else "none"
    best=max(line[1:],key=lambda a:priority(row[a]))
    form=row[best]
    hot=priority(form)>=.10
    def put(m,weights,ok,guard=False):
        for use2 in (False,True):
            ending="2" if use2 else ""
            select=marginal(weights,2) if use2 else weights
            base=z["base"+ending]
            add=next(k for k in ordered(select) if ok(k))
            if not guard or select[add]>=.75*select[base[-1]]:
                z[m+ending]=change(base,add)
    if a:
        out=line[line.index(a)+1]
        put("near",dist,lambda t:t[0]==a)
        if field=="clear":
            put("clear",dist,lambda t:t[0]==a)
        choice=a if field=="clear" else inside
        put("switch",dist,lambda t:t[0]==choice)
        put("out",dist,lambda t:t[:2]==choice+out)
        put("route",mix,lambda t:t[0]==choice)
        put("guard",mix,lambda t:t[0]==choice,True)
        for suf,pr in (("",mix),("2",marginal(mix,2))):
            z["soft"+suf]=ordered(pr)[:len(z["base"+suf])]
    for suf,p,p1 in (("",dist,mix),("2",marginal(dist,2),marginal(mix,2))):
        z["plain"+suf]=ordered(p)[:len(z["base"+suf])]
        z["allmix"+suf]=ordered(p1)[:len(z["base"+suf])]
    if hot:
        put("lead",mix,lambda t:t[0]==best)
        if form["c"]==2:
            put("article",mix,lambda t:t[0]==best and t[1]!=inside)
        elif form["c"]<=5:
            other=line[form["c"]]
            put("article",mix,lambda t:t[0]==best and other in t[1:])
    for k,t in z.items():
        assert len(t)==len(set(t))==(8 if k in TRI else 5)
        assert all(len(u)==len(set(u))==(3 if k in TRI else 2) and set(u)<=set(line) for u in t)
        if k.rstrip("2") in ("near","clear","switch","out","route","guard","lead","article"):
            old=z["base" if k in TRI else "base2"]
            assert old[:-1]==t[:-1]
    return dict(picks=z,focal=a,field=field,best=best,hot=hot,inside=inside,line=line)

def seal(inputs,truth,forecast,earlier,audit):
    h=Past()
    past=[]
    ledger,log={},{}
    for d,day in sorted(truth.items()):
        dawn=datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later=[]
        for when,v,y in past:
            if when<d and y["known"]<dawn:
                h.update(when,v,y)
            else:
                later.append((when,v,y))
        past=later
        if d>=FIRST:
            assert h.n==audit[d]["n"]
            ledger[d]={k:choose(k[:2],r,forecast[d][k],earlier[d][k]["picks"],h)
                       for k,r in sorted(inputs[d].items())}
            log[d]=dict(history=h.n,locked=digest(ledger[d]),start=digest(forecast[d]))
        for k,y in sorted(day.items()):
            if y.get("known") and racers(y):
                past.append((d,k[:2],y))
    return ledger,log
