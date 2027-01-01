"""Pre-start joint challenger estimates. No race-day labels or payments here."""
from math import log, exp, isclose
from x20_turn_model import S,M,Z,O,norm,clip
from x20_order_choice import Choice
from x20_wall_model import MOVES

IN="イン1着"
def features(f,x):
    line=f["line"]
    rows=f["rows"]
    b=line[0]
    p={a:rows[a]["win"] for a in line}
    market=norm({k:1./v for k,v in sorted(x["book"].items())}) if x["book"] else {}
    win={a:sum(v for t,v in market.items() if t[0]==a) for a in line}
    ex=x["ex"]
    pace={a:rows[a]["st"] for a in line}
    speed={a:ex[a][0] if ex else 0 for a in line}
    weather=x["weather"]
    sea=clip((weather[0]+weather[1]-6)/6,1.5) if weather else 0.
    head={}
    moves={}
    for i,a in enumerate(line):
        inner,outer=line[:i],line[i+1:]
        def lead(u,v):
            return clip((pace[v]-pace[u])/.04,2.)
        def stretch(u,v):
            return clip((speed[v]-speed[u])/12,2.)
        def attack(u,v):
            return .65*lead(u,v)+.35*stretch(u,v)
        challenge=max([attack(z,a) for z in outer[:2]] or [0])
        pressure=attack(a,inner[-1]) if inner else 0.
        delta=clip(log(win[a]/p[a]),1.5) if market else 0.
        head[a]=(p[a],[delta,clip(log(6*p[a]),2),pressure,challenge,sea*(i==0),
                      float(i==0),float(i==1),float(i>3),float(i==0 and not ex),
                      clip((sum(speed.values())/6-speed[a])/12,2)])
        if not i:continue
        u=inner[-1]
        near=outer[0] if outer else None
        def signal():
            if not market:return [0.]*9
            def stats(test):
                return sum(v for t,v in market.items() if t[0]==a and test(t))/win[a]
            back=stats(lambda t:t[1]==b)
            stays=stats(lambda t:b in t)
            follows=stats(lambda t:near is not None and near in t)
            old=stats(lambda t:u in t)
            slit=stats(lambda t:t[1] in outer)
            # Compare each follower's place support in this scenario with its general strength.
            def excess(h,rate):
                if not h:return 0.
                baseline=sum(v for t,v in market.items() if h in t and t[0]!=h)/(1-win[h])
                return clip((rate-baseline)*4,2)
            return [(back-.27)*3,(stays-.50)*3,excess(b,stays),excess(u,old),excess(near,follows),
                    (slit-.2)*3,clip(log(6*win[a]),2),clip(log(2*win[b]),2),delta]
        st=[lead(a,b),stretch(a,b),lead(a,u),stretch(a,u),challenge,
            max((attack(z,line[j-1]) for j,z in enumerate(inner) if j),default=0.),
            sea,clip((min(pace[z] for z in inner)-pace[a])/.04,2),
            float(i==1),float(i==2),float(i>=4)]
        moves[a]=(rows[a]['moves']['player'],rows[a]['moves']['venue'],signal(),st)
    return head,moves

def form(spec,tag):
    player,venue,market,st=spec
    if tag=='current':return {m:(player[m],[]) for m in MOVES}
    blend=.5 if tag=='blend' else 0.
    pri={m:player[m]*(1-blend)+venue[m]*blend for m in MOVES}
    raw=market if tag=='market' else market+st
    out={}
    for m in MOVES:
        # Market support for a surviving inside runner need not have the same
        # interpretation for a sweep as for a cut through the field.
        sign={M:1.,S:-1.,Z:-.12,O:0.}[m]
        gap={M:-.5,S:-.5,Z:1.,O:0.}[m]
        out[m]=(pri[m],[sign*z for z in raw]+[gap*z for z in raw])
    return out

def probabilities(frame,coef):
    return norm({a:p*exp(clip(sum(b*t for b,t in zip(coef,inp)),4))
                 for a,(p,inp) in frame.items()})

def predict(f,frames,tag,coef=(),head_coef=()):
    line=f['line']
    h,moves=frames
    head=probabilities(h,head_coef)
    joint={line[0]+IN:head[line[0]]}
    for a in line[1:]:
        cond=probabilities(form(moves[a],tag),coef)
        for move,p in cond.items():joint[a+move]=head[a]*p
    assert isclose(sum(joint.values()),1.,abs_tol=1e-8)
    return joint

def summarize(pr):
    inside=next(t for t in pr if t.endswith(IN))
    other=[t for t in pr if t!=inside]
    rank=sorted(other,key=lambda a:(-pr[a],a))
    best={m:max((a for a in other if a[1:]==m),key=pr.get) for m in MOVES}
    return dict(inside=inside[0],insideProb=round(pr[inside],7),
            routes=[[best[m][0],m,round(pr[best[m]],7)] for m in (M,S,Z)],
            counter=[rank[0][0],rank[0][1:],round(pr[rank[0]],7)])
