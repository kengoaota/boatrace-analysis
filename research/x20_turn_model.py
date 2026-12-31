"""Research only. Current outcomes are not accepted by predict()."""
from collections import Counter, defaultdict
from math import exp, isclose
from itertools import permutations
from x20_scene_rules import ORDERS, LANES
from x20_scene_focus import ranks

E, S, M, Z, O = "逃げ", "差し", "まくり", "まくり差し", "その他"
PRIOR = [.54, .145, .125, .108, .057, .025]
TYPES = [{E:.94,O:.06},{S:.67,M:.24,O:.09}] + [{S:.18,M:.37,Z:.35,O:.10}]*4


def method(s):
    return s if s in (E,S,M,Z) else O if s else ""


def clip(x, limit):
    return min(limit,max(-limit,x))


def norm(x):
    total = sum(x.values())
    return {k:t/total for k,t in x.items()}


def smooth(c, base, n):
    return norm({k:c[k]+n*v for k,v in base.items()})


class History:
    def __init__(self):
        self.courses = defaultdict(Counter)
        self.styles = defaultdict(Counter)
        self.st = defaultdict(Counter)
        self.follow = defaultdict(Counter)
        self.n = 0

    def add(self,v,y):
        if not y.get("racers") or not y.get("w") or y.get("refund"):
            return
        self.n += 1
        r = y["racers"]
        for l,(p,c,rank) in r.items():
            for key in (("*",c),(p,0),(p,c)):
                self.st[key].update(n=1,total=rank)
        a,b,h = y["w"]
        p,c,_ = r[a]
        style = method(y["style"])
        for k in ("*",v):
            self.courses[k][c] += 1
        if style:
            for k in ("*",v,p):
                self.styles[k,c][style] += 1
            for k in ("*",style):
                self.follow[c,k][r[b][1],r[h][1]] += 1

    def rate(self,v):
        base = smooth(self.courses["*"],dict(enumerate(PRIOR,1)),100)
        return smooth(self.courses[v],base,72)

    def bias(self,p,c):
        if not p:
            return 0.
        a,b,z = self.st[p,0],self.st[p,c],self.st["*",c]
        ref = (z["total"]+105)/(z["n"]+30)
        global_d = (a["total"]-3.5*a["n"])/(10+a["n"])
        return (b["total"]-ref*b["n"]+10*global_d)/(b["n"]+10)

    def given_win(self,v,p,c):
        base = smooth(self.styles["*",c],TYPES[c-1],36)
        venue = smooth(self.styles[v,c],base,42)
        return smooth(self.styles[p,c],venue,16) if p else venue

    def routes(self,c,s):
        other = set(range(1,7))-{c}
        base = smooth(self.follow[c,"*"],{k:.05 for k in permutations(sorted(other),2)},50)
        joint = smooth(self.follow[c,s],base,55)
        return {k:(joint[k]/base[k])**.65 for k in base}


def forecast(h,v,x):
    ex, card, test, book = (x[f] for f in ("ex","entry","st","book"))
    line = "".join(sorted(LANES,key=lambda a:ex[a][1])) if ex else LANES
    courses = {a:i for i,a in enumerate(line,1)}
    rates = h.rate(v)
    sea = x["weather"]
    rough = bool(sea and (sea[0]>=5 or sea[1]>=5))
    down = .65 if rough else 1.
    st, power, times, player, st_hist = {},{},{},{},{}
    tests = [t for t in test.values() if t is not None]
    mid = sorted(tests)[len(tests)//2] if tests else 0.
    mean = sum(t[0] for t in ex.values())/6 if ex else 0.
    for a in LANES:
        p,g,f,t,w,loc,motor = card[a] if card else (None,None,0,.17,5.3,None,None)
        player[a] = p
        times[a] = ex[a][0] if ex else mean
        z = test.get(a)
        # Signed exhibition F is just a noisy trial; the card F count is separate.
        adj = clip((z-mid)*.14,.018)*down if z is not None else 0.
        st_hist[a] = h.bias(p,courses[a])
        st[a] = .17+clip(t-.17,.055)*.78+.012*f+.014*st_hist[a]+adj
        power[a] = (.30*(w-5.3)+.085*clip((loc or w)-w,2)+.012*clip((motor or 34)-34,20)
                    +.028*clip(mean-times[a],15)*down-6.0*(st[a]-.17))
    def gap(a):
        c = courses[a]
        if c==1:
            return 0.
        inside = line[c-2]
        return down*clip((st[inside]-st[a])/.042+(times[inside]-times[a])/20,2.)
    def attack(a):
        c = courses[a]
        g = gap(a)
        if c==1:
            return -.28*max(0,gap(line[1]))-.17*max(0,gap(line[2]))
        return .27*g-.12*max(0,gap(line[c])) if c<6 else .27*g
    win = norm({a:rates[courses[a]]*exp(power[a]+attack(a)) for a in LANES})
    runner = {a:[1,.94,.84,.73,.62,.49][courses[a]-1]*exp(.8*power[a]) for a in LANES}
    raw = {}
    for k in ORDERS:
        a,b,t = k
        s = sum(runner.values())-runner[a]
        raw[k] = win[a]*runner[b]/s*runner[t]/(s-runner[b])
    odds = norm({k:1/book[k] for k in ORDERS}) if book else None
    neutral = {k:.70*odds[k]+.30*raw[k] for k in ORDERS} if book else raw
    paths, joint, mixed = {}, {}, Counter()
    for a in LANES:
        c = courses[a]
        pool = {k:p for k,p in neutral.items() if k[0]==a}
        g = gap(a)
        # A late immediate inside neighbour favours sweeping; a second
        # strong inside starter can leave a narrower opening instead.
        wall = max(0,(st[a]-min(st[b] for b in line[:c-2]))/.05) if c>=3 else 0
        signs = {E:0,S:-.42*g,M:.65*g-.28*wall,Z:.08*g+.17*wall,O:0}
        styles = norm({s:p*exp(signs[s]) for s,p in h.given_win(v,player[a],c).items()})
        for s,p in styles.items():
            factors = h.routes(c,s)
            cond = norm({k:w*factors[courses[k[1]],courses[k[2]]] for k,w in pool.items()})
            joint[a,s] = sum(pool.values())*p
            paths[a,s] = cond
            for k,q in cond.items():
                mixed[k] += joint[a,s]*q
    assert all(isclose(sum(x.values()),1) for x in (joint,neutral,mixed))
    ordered = sorted(joint,key=lambda z:(-joint[z],z))
    def branch(key):
        a,s = key
        c = courses[a]
        inner = line[c-2] if c>1 else None
        return dict(boat=a,course=c,move=s,mass=round(joint[key],6),
                    inside=inner,edge=round(gap(a),3),follow=sorted(paths[key],key=lambda k:(-paths[key][k],k))[:3])
    alt = next(t for t in ordered if t[1] in (S,M,Z))
    escape = joint[line[0],E]
    group = "strong" if escape>=.60 else "open" if escape<.40 else "mixed"
    def tickets(p):
        triples,pairs = ranks(p)
        return [triples[:8],pairs[:5]]
    ranked = tickets(mixed)
    # Fixed-cost hedge. Only when the inside escape is uncertain.
    hedge = ranked[0][:]
    if group!="strong" and alt[0]!=line[0]:
        hedge = list(dict.fromkeys(hedge[:6]+branch(alt)["follow"][:2]+hedge))[:8]
    out = dict(line=line,ex=bool(ex),card=bool(card),market=bool(book),sea=sea,m=x["m"],
                group=group,escape=round(escape,6),leader=branch(ordered[0]),second=branch(ordered[1]),
                counter=branch(alt),inside=branch((line[0],E)),
                start=[round(st[a],4) for a in line],hist=[round(st_hist[a],3) for a in line],
                trial=[test.get(a) for a in line],time=[times[a] if ex else None for a in line],
                probabilities={a+s:round(joint[a,s],8) for a,s in ordered},
                neutral=tickets(neutral),turn=ranked,hedge=hedge,quotes=tickets(odds) if odds else None)
    from x20_turn_probe import trace
    out["trace"] = trace(out,branch,odds)
    return out
