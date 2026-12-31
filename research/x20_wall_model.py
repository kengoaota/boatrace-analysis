"""Predict the relative start, winner and winning move separately, from previous days only."""
from collections import Counter,defaultdict
from datetime import datetime
from math import log,isclose
from x20_order_choice import Choice
from x20_scene_source import FIRST,digest
from x20_turn_model import History,M,Z,S,E,O,method,norm,clip,TYPES

MOVES=(M,S,Z,O)
MODELS=("fixed","old","venue","wall","player")
def racers(y):
    return bool(y.get("w") and y.get("racers") and not y.get("refund"))

def flags(y,line,a):
    inner=line[:line.index(a)]
    ranks={k:v[2] for k,v in y["racers"].items()}
    return (int(ranks[a]<ranks[inner[-1]]),int(ranks[a]<min(ranks[b] for b in inner)))

def branch(y):
    s=method(y["style"])
    return s if s in MOVES else O

class Stats(History):
    def __init__(self):
        super().__init__()
        self.book=defaultdict(Counter)

    def learn(self,v,y):
        self.add(v,y)
        lineup="".join(sorted(y["racers"],key=lambda a:y["racers"][a][1]))
        w=y["w"][0]
        for i,a in enumerate(lineup,1):
            pid,c,rank=y["racers"][a]
            assert c==i
            near,allin=flags(y,lineup,a) if i>1 else (0,0)
            outcome=branch(y)
            for label in ("*",v,pid):
                z=self.book[label,i]
                z.update(n=1,rank=rank,near=near,clear=allin,win=int(w==a),late=int(rank>=5),
                         passed=int(outcome==M and lineup.index(w)>i-1))
                if w==a:
                    z[outcome]+=1

    def rate(self,c,key,default):
        z=self.book["*",c]
        return (z[key]+40*default)/(z["n"]+40)

    def excess(self,p,c,key,den="n"):
        if not p:
            return 0.
        def diff(i):
            g=self.book["*",i]
            z=self.book[p,i]
            return z[key]-g[key]*z[den]/max(1,g[den]),z[den]
        courses=range(1 if den=="n" else 2,7)
        cnt=sum(diff(i)[1] for i in courses)
        global_d=sum(diff(i)[0] for i in courses)/(cnt+(12 if den=="n" else 6))
        d,n=diff(c)
        weight=6 if den=="n" else 4
        return (d+weight*global_d)/(n+weight)

    def prior(self,v,i):
        typ=TYPES[i-1]
        base=self.book["*",i]
        local=self.book[v,i]
        national=norm({m:base[m]+35*typ.get(m,.005) for m in MOVES})
        venue=norm({m:local[m]+45*national[m] for m in MOVES})
        return national,venue

def binary(p,f):
    return {0:(1-p,(0.,)*len(f)),1:(p,tuple(f))}

def style_frame(pr,base,personal):
    vs={}
    for m in MOVES:
        sign={M:1.,S:-1.,Z:-.3,O:0.}[m]
        f=[float(m==a) for a in MOVES[:3]]+[x*sign for x in base]+[float(m==Z)*base[2]]
        if personal is not None:
            f.extend([personal[m],personal[M]*sign,personal["seen"]*sign])
        vs[m]=(pr[m],f)
    return vs

class System:
    def __init__(self):
        self.h=Stats()
        self.fit={}

    def estimate(self,lab,frame,penalty):
        if lab not in self.fit:
            self.fit[lab]=Choice(len(next(iter(frame.values()))[1]),penalty)
        return self.fit[lab].prob(frame)

    def forecast(self,v,r):
        h=self.h
        p,x=r["p"],r["x"]
        line=p["line"]
        ids={a:x["entry"][a][0] if x["entry"] else None for a in line}
        avg={a:x["entry"][a][3] if x["entry"] else .17 for a in line}
        marks={a:x["entry"][a][2] if x["entry"] else 0 for a in line}
        strength={a:x["entry"][a][4] if x["entry"] else 5.3 for a in line}
        hist={a:h.bias(ids[a],i) for i,a in enumerate(line,1)}
        passed={a:h.excess(ids[a],i,"passed") for i,a in enumerate(line,1)}
        late={a:h.excess(ids[a],i,"late") for i,a in enumerate(line,1)}
        trial={a:x["st"].get(a) or 0 for a in line}
        st=dict(zip(line,p["start"]))
        times={a:x["ex"][a][0] if x["ex"] else 0 for a in line}
        def prop(a):
            return sum(v for t,v in sorted(r["dist"].items()) if t[0]==a)
        win=norm({a:prop(a) for a in line})
        old=p["probabilities"]
        win0=norm({a:sum(v for k,v in sorted(old.items()) if k[0]==a) for a in line})
        out={}
        learn={}
        for i,a in enumerate(line,1):
            pid=ids[a]
            starts=h.book[pid,i]["n"] if pid else 0
            allstarts=h.st[pid,0]["n"] if pid else 0
            q=dict(c=i,card=bool(pid),runs=starts,allruns=allstarts,
                   past=h.book[pid,i]["win"] if pid else 0,age=round(hist[a],4),
                   st=st[a],win=win[a],old=win0[a])
            out[a]=q
            if i==1:
                continue
            inner=line[:i-1]
            b=inner[-1]
            def gap(table,near,scale):
                return clip(((table[b] if near else min(table[t] for t in inner))-table[a])/scale,2.)
            def fast(table,scale):
                return [gap(table,True,scale),gap(table,False,scale)]
            f=[1.,(i-3.5)/2,*fast(avg,.04),*fast(hist,1.),*fast(trial,.15),
               *fast(times,14),*fast(st,.04),min(1,marks[a]),min(1,marks[b]),
               late[b]*4,late[a]*4,clip((strength[a]-strength[b])/2,2),
               float(not x["entry"]),float(not x["ex"])]
            lf={}
            for k,base in (("near",.45),("clear",.9/i)):
                u=h.rate(i,k,base)
                form=binary(u,f)
                q[k]=self.estimate(k,form,80)[1]
                q[k+"0"]=u
                lf[k]=form
            prior,venue=h.prior(v,i)
            old_move=norm({m:max(1e-6,old.get(a+m,0.)) for m in MOVES})
            raw=clip(log(old_move[M]/(1.-old_move[M]))-log(venue[M]/(1.-venue[M])),2.)
            features=[4*(q["near"]-q["near0"]),4*(q["clear"]-q["clear0"]),
                      gap(st,False,.04),gap(times,True,14),gap(st,True,.04),
                      gap(times,False,14),4*passed[b],4*max(passed[t] for t in inner),
                      clip((strength[a]-strength[b])/2,2),raw,
                      float(i==2),float(i>=4),float(not x["entry"])]
            profile={m:6*h.excess(pid,i,m,"win") for m in MOVES}
            profile["seen"]=min(1,q["past"]/3)
            moves={"old":old_move,"fixed":prior,"venue":venue}
            for tag,extras in (("wall",None),("player",profile)):
                frame=style_frame(venue,features,extras)
                lf[tag]=frame
                moves[tag]=self.estimate(tag,frame,40)
            learn[a]=lf
            q.update(moves=moves,speed=times[b]-times[a],adj=round(st[b]-st[a],4),
                     min_gap=round(min(st[t] for t in inner)-st[a],4),
                     rank=round(hist[b]-hist[a],5),force=round(profile[M],6))
        wf={}
        for i,a in enumerate(line,1):
            outer=line[i:]
            own=out[a]
            danger=max((out[t]["near"]-out[t]["near0"] for t in outer[:1]),default=0.)
            attack=max((out[t]["clear"]-out[t]["clear0"] for t in outer),default=0.)
            z=h.excess(ids[a],i,"win")
            wf[a]=(win[a],(float(i==1),float(i==2),float(i>=5),4*danger,4*attack,
                  4*(own.get("near",0)-own.get("near0",0)),4*(own.get("clear",0)-own.get("clear0",0)),
                  4*z,4*passed[a],4*late[a],hist[a],clip(log(win[a]*6),2),
                  float(i==1 and not x["book"]),float(i==1 and not x["entry"])))
        tuned=self.estimate("head",wf,110)
        for a in line:
            out[a]["tuned"]=tuned[a]
        assert all(isclose(sum(q[k] for q in out.values()),1) for k in ("tuned","old","win"))
        return dict(line=line,rows=out,ex=bool(x["ex"]),card=bool(x["entry"]),market=bool(x["book"])),(wf,learn)

    def learn(self,v,y,frames):
        self.h.learn(v,y)
        if not frames:
            return
        wf,rows=frames
        line="".join(wf)
        w=y["w"][0]
        self.fit["head"].add(wf,w)
        for a,obj in rows.items():
            near,clear=flags(y,line,a)
            self.fit["near"].add(obj["near"],near)
            self.fit["clear"].add(obj["clear"],clear)
            if a==w and y["style"]:
                for m in ("wall","player"):
                    self.fit[m].add(obj[m],branch(y))

def freeze(inputs,truth):
    model=System()
    pending=[]
    forecasts={}
    audit={}
    for d,items in sorted(truth.items()):
        dawn=datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later=[]
        for day,v,y,frames in pending:
            if day<d and y["known"]<dawn:
                model.learn(v,y,frames)
            else:
                later.append((day,v,y,frames))
        pending=later
        for fitted in model.fit.values():
            fitted.finish()
        train={}
        if d>=FIRST:
            today={}
            for k,r in sorted(inputs[d].items()):
                today[k],train[k]=model.forecast(k[:2],r)
            forecasts[d]=today
            audit[d]=dict(history=model.h.n,rows={k:f.n for k,f in model.fit.items()},ledger=digest(today))
        for k,y in sorted(items.items()):
            if racers(y) and y.get("known"):
                pending.append((d,k[:2],y,train.get(k)))
    return forecasts,audit
