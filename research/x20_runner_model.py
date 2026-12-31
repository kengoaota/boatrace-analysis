"""Fit the order within each hypothetical winning boat and two followers."""
from collections import Counter,defaultdict
from math import log,isclose
from datetime import datetime
from x20_scene_rules import ORDERS,LANES
from x20_order_choice import Choice
from x20_turn_model import E,S,M,Z,clip,norm
from x20_runner_source import flip,lane_scores
from x20_scene_source import digest,FIRST

PAIRS = [t for t in ORDERS if t[1]<t[2]]
FEATURES = ("prior market model depth inside avgst start time ability local motor grade flight "
            "recent lane_form finish site course duel adjacent outside hold block "
            "sweep_trail center attack escape_pressure swell").split()

def key(t):
    return min(t,flip(t))

def logratio(a,b):
    return clip(log(a/b),2.)*.5

class History:
    def __init__(self):
        self.trails = defaultdict(Counter)
        self.form = defaultdict(Counter)
        self.n = 0

    def add(self,v,y):
        lanes = y.get("racers")
        if not lanes or y.get("refund") or not y.get("w"):
            return
        self.n += 1
        first,second,third = y["w"]
        a,b,c = (lanes[s][1] for s in y["w"])
        for x,j in ((second,1),(third,-1)):
            pid,lane,_ = lanes[x]
            for k in (("*",lane),(pid,0),(pid,lane)):
                self.form[k].update(n=1,gap=j)
        for group in (("*",a),(v,a),("*",0)):
            self.trails[group][b,c] += 1

    def trail(self,v,a,b,c):
        def diff(group):
            s = self.trails[group]
            return s[b,c]-s[c,b],s[b,c]+s[c,b]
        g,n = diff(("*",0))
        x,m = diff(("*",a))
        z,l = diff((v,a))
        course = (x+40*g/(n+55))/(m+40)
        return ((z-l*course)/(l+26)*2.5,course)

    def record(self,pid,c):
        base = self.form["*",c]
        rate = base["gap"]/(base["n"]+45)
        if not pid:
            return (0.,0.,rate*3.)
        allp,h = self.form[pid,0],self.form[pid,c]
        return (allp["gap"]*3/(allp["n"]+13),(h["gap"]-h["n"]*rate)*4/(h["n"]+9),rate*3.)

def build(r,h,v):
    x,p,plain,move = (r[f] for f in ("x","p","plain","move"))
    line = p["line"]
    t,ex = lane_scores(r)
    sea = p["sea"]
    rough = bool(sea and (sea[0]>=5 or sea[1]>=5))
    scale = .65 if rough else 1.
    quote = norm({z:1/x["book"][z] for z in ORDERS}) if x["book"] else None
    mass = {z:(.45*plain[z]+.30*move[z]+.25*quote[z]) if quote else
            (.65*plain[z]+.35*move[z]) for z in ORDERS}
    courses = {a:i for i,a in enumerate(line,1)}
    profiles,style = {},{}
    mean = sum(ex.values())/6 if p["ex"] else 0.
    for a in LANES:
        c = courses[a]
        pid,cl,f,st,w,local,motor = x["entry"][a] if x["entry"] else (None,None,0,.17,5.3,None,None)
        inner = line[c-2] if c>1 else a
        before = scale*clip((t[inner]-t[a])/.045,1.5)
        grade = {"A1":1.,"A2":.45,"B1":-.35,"B2":-1.}.get(cl,0.)
        profiles[a] = ((3.5-c)/2.5,float(c==1),clip((.17-st)/.05,1.5),
                       clip((.17-t[a])/.045,1.6),scale*clip((mean-ex[a])/10,1.7) if p["ex"] else 0.,
                       clip((w-5.3)/2,1.7),clip(((local or w)-w)/2,1.4),clip(((motor or 34)-34)/16,1.6),
                       grade,min(f,2),*h.record(pid,c),before)
        style[a] = norm({k[1:]:z for k,z in p["probabilities"].items() if k[0]==a})
    def triplet(z):
        a,b,c = z
        ca,cb,cc = (courses[i] for i in z)
        e,s,m,j = (style[a].get(k,0.) for k in (E,S,M,Z))
        u = profiles[b]
        f,g = h.trail(v,ca,cb,cc)
        alt = flip(z)
        market = logratio(quote[z],quote[alt]) if quote else 0.
        model = logratio(plain[z],plain[alt])
        d = (logratio(mass[z],mass[alt]),market,model,*u[:13],f,g,u[-1],
             float(abs(cb-ca)==1),float(cb>ca),float(cb==1)*(s+j),
             m*float(cb<ca),m*float(cb==ca+1),float(cb in (3,4))*e,
             float(b==p["counter"]["boat"])*p["counter"]["mass"]*4,e*u[-1],float(rough)*u[0])
        assert len(d)==len(FEATURES)
        return (mass[z],d)
    return {z:{z:triplet(z),flip(z):triplet(flip(z))} for z in PAIRS}

def forecast(frames,model):
    score,conditional,initial = {},{},{}
    for q,frame in frames.items():
        total = sum(a for a,_ in frame.values())
        est = model.prob(frame)
        for t,p in est.items():
            score[t] = p*total
            conditional[t] = p
            initial[t] = frame[t][0]/total
        assert isclose(score[q]+score[flip(q)],total)
    assert isclose(sum(score.values()),1.)
    return score,conditional,initial

def freeze(inputs,truth,policy):
    """All 60 pairs are predicted first. Each race can then supply one example."""
    h,model = History(),Choice(len(FEATURES),ridge=115.)
    pending,locked,audit,weights = [],{},{},{}
    for d,results in sorted(truth.items()):
        midnight = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later = []
        for day,k,y,frame in pending:
            if day>=d or y["known"]>=midnight:
                later.append((day,k,y,frame))
                continue
            h.add(k[:2],y)
            if frame:
                model.add(frame,y["w"])
        pending = later
        model.finish()
        saved = {}
        if d>=FIRST:
            locked[d] = {}
            weights[d] = [round(v,10) for v in model.beta]
            for k,rec in sorted(inputs[d].items()):
                frames = build(rec,h,k[:2])
                saved[k] = frames
                locked[d][k] = policy(rec,*forecast(frames,model))
            audit[d] = dict(ledger=digest(locked[d]),n=model.n,history=h.n,weights=digest(weights[d]))
        for k,y in sorted(results.items()):
            if not y.get("known") or not y.get("w") or y.get("refund"):
                continue
            chosen = saved[k][key(y["w"])] if k in saved else None
            pending.append((d,k,y,chosen))
    return locked,audit,weights
