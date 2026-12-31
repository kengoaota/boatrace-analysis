"""Chronological conditional choice of winner, runner-up and third.
All first-place and ordered two-place prefixes are generated before settlement.
Standard library only. No returns, prices after T-15 or race-day labels enter fitting.
"""
from collections import Counter,defaultdict
from math import exp,log,sqrt,isclose
from x20_scene_rules import LANES,ORDERS
from x20_turn_model import E,S,M,Z,PRIOR,clip,norm

FIRST_PAIRS = sorted(set(z[:2] for z in ORDERS))
PREFIXES = ("",*LANES,*FIRST_PAIRS)
OPTIONS = {q:tuple(a for a in LANES if a not in q) for q in PREFIXES}
PODIUM = (.812,.620,.555,.458,.343,.212)
OTHER = (1.,.91,.83,.74,.59,.43)

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def solve(matrix,y):
    """Cholesky solve for the ridge-regularized positive definite information."""
    n = len(y)
    mat = [[0.]*n for _ in y]
    for i in range(n):
        for j in range(i+1):
            t = matrix[i][j]-dot(mat[i][:j],mat[j][:j])
            mat[i][j] = sqrt(t) if i==j else t/mat[j][j]
    ans = list(y)
    for i in range(n):
        ans[i] = (ans[i]-dot(mat[i][:i],ans[:i]))/mat[i][i]
    for i in reversed(range(n)):
        ans[i] = (ans[i]-sum(mat[j][i]*ans[j] for j in range(i+1,n)))/mat[i][i]
    return ans

class Choice:
    """One batch Newton update at dawn with retained curvature from prior days."""
    def __init__(self,n,ridge=110.):
        self.beta = [0.]*n
        self.info = [[ridge*float(i==j) for j in range(n)] for i in range(n)]
        self.grad = [0.]*n
        self.n = self.batch = 0

    def prob(self,frame):
        return norm({a:p*exp(clip(dot(self.beta,f),12)) for a,(p,f) in frame.items()})

    def add(self,frame,winner):
        pr = self.prob(frame)
        n = len(self.beta)
        mean = [0.]*n
        for a,(_,f) in frame.items():
            wt = pr[a]
            for i in range(n):
                mean[i] += f[i]*wt
        for i in range(n):
            self.grad[i] += frame[winner][1][i]-mean[i]
        for a,(_,f) in frame.items():
            d = [x-y for x,y in zip(f,mean)]
            wt = pr[a]
            for i in range(n):
                w = d[i]*wt
                if w:
                    row = self.info[i]
                    for j in range(i+1):
                        row[j] += w*d[j]
        self.batch += 1

    def finish(self):
        if self.batch:
            move = solve(self.info,self.grad)
            self.beta = [b+s for b,s in zip(self.beta,move)]
            self.grad = [0.]*len(self.beta)
            self.n += self.batch
            self.batch = 0

class History:
    def __init__(self):
        self.follow = defaultdict(Counter)
        self.racer = defaultdict(Counter)
        self.n = 0

    def learn(self,v,y):
        if not y.get("racers") or y.get("refund") or not y.get("w"):
            return
        r = y["racers"]
        s = tuple(r[a][1] for a in y["w"])
        self.n += 1
        for i,c in enumerate(s):
            for venue in ("*",v):
                self.follow[venue,s[:i]][c] += 1
        for a,(p,c,_) in r.items():
            for code in (0,c):
                h = self.racer[p,code]
                h["n"] += 1
                h["res"] += float(a in y["w"])-PODIUM[c-1]
                for j in range(3):
                    h[j] += float(y["w"][j]==a)

    def form(self,p,c):
        if not p:
            return (0.,(0.,0.,0.))
        g,h = self.racer[p,0],self.racer[p,c]
        top = g["res"]/(g["n"]+14)
        return (clip((h["res"]+top*12)/(h["n"]+12),.30),
                tuple(clip((g[i]-sum(g[j] for j in range(3))/3)/(g["n"]+20),.20) for i in range(3)))

    def distribution(self,v,q):
        rates = OTHER if q else PRIOR
        allp = norm({i:r for i,r in enumerate(rates,1) if i not in q})
        nat = self.follow["*",q]
        natp = norm({i:nat[i]+75*p for i,p in allp.items()})
        if v is None:
            return natp
        local = self.follow[v,q]
        return norm({i:local[i]+(90 if q else 72)*p for i,p in natp.items()})

def market(book):
    z = Counter()
    for t,x in book.items():
        for i in (1,2,3):
            z[t[:i]] += 1./x
    return z

CORE = "prior win local motor start time form place grade flight inside depth frame venue book course_if_no_market win_if_no_market".split()
MOVE = "inner_st outer_st ex_gap attack_under pressure race_out gap_follow hold cut_in sweep_out sweep_in third_trail push weather".split()

def features(h,v,x,p):
    """Return all 37 hypothetical groups, never a selected result prefix."""
    line = p["line"]
    course = {a:i for i,a in enumerate(line,1)}
    T = dict(zip(line,p["start"]))
    times = dict(zip(line,p["time"]))
    mean = sum(times.values())/6 if p["ex"] else None
    book = market(x["book"])
    loc = h.distribution(v,())
    national = h.distribution(None,())
    water = p["sea"]
    rough = bool(water and (water[0]>=5 or water[1]>=5))
    scale = .65 if rough else 1.
    specs = {}
    for a in LANES:
        c = course[a]
        pid,g,f,st,w,local,motor = x["entry"][a] if x["entry"] else (None,None,0,.17,5.3,None,None)
        form,pos = h.form(pid,c)
        time = scale*clip((mean-times[a])/10,1.8) if p["ex"] else 0.
        inside = line[c-2] if c>1 else None
        outside = line[c] if c<6 else None
        before = scale*clip((T[inside]-T[a])/.05,1.5) if inside else 0.
        after = scale*clip((T[a]-T[outside])/.05,1.5) if outside else 0.
        exdiff = scale*clip((times[inside]-times[a])/12,1.5) if p["ex"] and inside else 0.
        start = clip((.17-T[a])/.04,1.8)
        localdiff = clip(((local or w)-w)/2,1.25)
        mot = clip(((motor or 34)-34)/16,1.6)
        cls = {"A1":1.,"A2":.45,"B1":-.35,"B2":-1.}.get(g,0.)
        power = .32*(w-5.3)+.14*localdiff+.16*mot+.18*start+.21*time+.48*form
        core = (clip((w-5.3)/2,1.8),localdiff,mot,start,time,form*5,cls,min(2,f),float(c==1),
                (3.5-c)/2.5,(c-int(a))/3,clip(log(loc[c]/national[c]),.8))
        route = norm({k[1:]:s for k,s in p["probabilities"].items() if k[0]==a})
        specs[a] = (power,core,pos,(before,after,exdiff),route)
    result = {}
    for q in PREFIXES:
        j = len(q)
        first = q[:1]
        options = OPTIONS[q]
        hist = h.distribution(v,tuple(course[a] for a in q))
        phys = norm({a:hist[course[a]]*exp((1.,.83,.68)[j]*specs[a][0]) for a in options})
        implied = norm({a:book[q+a] for a in options}) if book else None
        group = {}
        for a in options:
            power,info,pos,duel,style = specs[a]
            c = course[a]
            base = .72*implied[a]+.28*phys[a] if book else phys[a]
            core = (clip(log(base*len(options)),2.5),*info[:6],pos[j]*6,*info[6:],
                    clip(log(implied[a]/phys[a]),2) if book else 0.,
                    0. if book else info[9],0. if book else info[0])
            b,after,gap = duel
            leader = course[first] if j else 0
            move = specs[first][4] if j else style
            m,s,z,e = (move.get(k,0.) for k in (M,S,Z,E))
            rival = scale*clip((T[a]-T[first])/.05,1.5) if j else 0.
            path = (*duel, b*m, after*(1. if c in (1,2) else 0.),
                    e*float(c>=4), rival*float(c>leader) if j else 0.,
                    s*float(c==1), z*float(c==1),m*float(c==leader+1) if j else 0.,
                    m*float(c<leader), float(j==2 and c==course[q[-1]]+1),
                    float(a==p["counter"]["boat"] and j>0)*p["counter"]["mass"]*4,
                    float(rough)*(3.5-c)/2.5)
            assert len(core)==len(CORE) and len(path)==len(MOVE)
            group[a] = (base,core+path)
        result[q] = group
    return result

def initialize():
    return {name:[Choice(n) for _ in range(3)] for name,n in
            (("plain",len(CORE)),("move",len(CORE)+len(MOVE)))}

def joint(models,frames):
    part = {"":1.}
    for q,frame in frames.items():
        for a,p in models[len(q)].prob(frame).items():
            part[q+a] = part[q]*p
    dist = {k:part[k] for k in ORDERS}
    assert isclose(sum(dist.values()),1.)
    return dist
