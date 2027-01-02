"""Research only: evaluate an inside-podium probability and a separately frozen wind vote."""
from collections import Counter,defaultdict
from math import exp,log
from x20_order_choice import Choice
from x20_turn_model import clip,norm,M
from x20_flow_weather import frame
from x20_flow_model import marginal
from x20_cover_head import heads

ALERT=.30
def absent(orders,boat):
    return sum(v for t,v in sorted(orders.items()) if boat not in t)/sum(orders.values())

def binary(p,f):
    return {0:(1-p,[0.]*len(f)),1:(p,f)}

def logit(p):
    return log(max(p,1e-9)/max(1-p,1e-9))

def one_change(base,dist,prices,inside,prob,require_new=False):
    """Protect the leading two tickets and all heads. Never use realized dividends."""
    if not prices or prob<ALERT or (require_new and any(inside not in t for t in base)):return base
    old=absent(dist,inside)
    weights={t:v*(prob/old if inside not in t else (1-prob)/(1-old)) for t,v in dist.items()}
    counts=Counter(t[0] for t in base)
    pairs=Counter(t[:2] for t in base)
    options=[]
    for t,v in weights.items():
        if t in base or inside in t:continue
        for j,u in enumerate(base[2:],2):
            if inside not in u or pairs[u[:2]]<=1 or counts[u[0]]<=1:continue
            delta=v-weights[u]
            if delta<=0 or v*min(prices[t],50)<=weights[u]*min(prices[u],50):continue
            options.append((round(delta,13),j,t))
    if not options:return base
    _,j,t=max(options)
    return base[:j]+[t]+base[j+1:]

class Study:
    def __init__(self,courses):
        self.courses=courses
        self.previous=defaultdict(Counter)
        self.within=defaultdict(Counter)
        self.votes=defaultdict(Counter)
        self.fits=[Choice(16,100.),Choice(20,100.)]

    def finish(self):
        for f in self.fits:f.finish()

    def train(self,learn,w):
        line,models,key,p,weather=learn
        target=int(line[0] not in w)
        for f,v in zip(self.fits,models):f.add(v,target)
        v,code=key
        residual=Counter({j:int(w[0]==a)-p[a] for j,a in enumerate(line)})
        residual['out']=target-models[0][1][0]
        residual['n']=1
        self.within[v].update(residual)
        if weather:
            mean,fx,weight=weather
            self.previous[key].update({i:weight*(z-mean[i]) for i,z in enumerate(fx[w])})
            self.previous[key]['n']+=1
            self.votes[key].update(residual)

    def predict(self,k,base,q,wind,joint,opened):
        line=q['line']
        inside=line[0]
        v=k[:2]
        x=q['x']
        rows=q['f']['rows']
        e=x.get('entry')
        sea=x.get('weather')
        prices=x.get('book') or {}
        dist=q['dist']
        h=heads(q['f'],'blend')
        p=norm(dict(zip(h['order'],h['prob'])))
        raw=absent(dist,inside)
        joint0=absent(joint,inside)
        code=(v,wind)
        velocity=clip((sea[0]-3)/3,1.5) if sea else 0
        wave=clip((sea[1]-3)/4,1.5) if sea else 0
        original=soft=p
        weather=None
        wa=0.
        seen=0
        if wind:
            seen,r,mean,fx,weight=frame(q,code,self.previous)
            weather=mean,fx,weight
            if seen>=8:
                p0,pr=marginal(dist,1),marginal(r,1)
                original=norm({a:p[a]*pr[a]/p0[a] for a in p})
                wa=clip(5*(absent(r,inside)-raw),1.)
            # Center the same-direction residual on the venue's general residual.
            # Shrink thin cells, never pool numerical direction IDs across venues.
            if seen>=3:
                n=self.within[v]['n']
                def bias(j):
                    excess=self.votes[code][j]-seen*self.within[v][j]/(n+40)
                    return clip(3*weight*excess/(seen+35),.25)
                soft=norm({a:p[a]*exp(bias(line.index(a))) for a in p})
        outside=line[1:]
        threat=max(outside,key=lambda a:rows[a]['win']*rows[a]['moves']['player'][M])
        sweep=rows[threat]['win']*rows[threat]['moves']['player'][M]
        strongest=max(rows[a]['clear']-rows[a]['clear0'] for a in outside)
        timing=rows[inside]['st']-min(rows[a]['st'] for a in outside)
        ex=x.get('ex')
        slow=(ex[inside][0]-sum(z[0] for z in ex.values())/6)/10 if ex else 0.
        pid,rank,flag,st,strength,local,motor=e[inside] if e else [None,None,0,.17,5.3,None,None]
        rider=self.courses.form(pid,0,M,'out') if pid else 0.
        market=absent({t:1/o for t,o in prices.items()},inside) if prices else raw
        inputs=[1.,logit(raw)+1.6,p[inside]*2-1,logit(market)-logit(raw),
                (strength-5.3)/2,((local or strength)-strength)/2,((motor or 34)-34)/16,
                min(flag,1),slow,timing/.04,sweep*5,4*strongest,rider,
                float(not prices),float(not e),float(inside!='1')]
        residual=self.within[v]['out']/(self.within[v]['n']+50)
        basic=[clip(z,2.) for z in inputs]
        models=[binary(joint0,basic),binary(joint0,basic+[velocity,wave,wa,clip(5*residual,1.)])]
        corrected,both=(model.prob(a)[1] for model,a in zip(self.fits,models))
        risks=dict(raw=raw,joint=joint0,rider=corrected,full=both)
        bets=dict(base=base,open=opened,
                  joint=one_change(base,joint,prices,inside,joint0),
                  full=one_change(base,joint,prices,inside,both),
                  empty=one_change(base,joint,prices,inside,both,True))
        for ts in bets.values():
            assert len(ts)==len(set(ts))==8 and len(set(ts)-set(base))<=1
            assert {t[0] for t in base}<={t[0] for t in ts}
        assert all(0<z<1 for z in risks.values())
        prob=dict(base=p,fixed=original,center=soft)
        out=dict(inside=inside,risks=risks,tickets=bets,wind=wind,seen=seen,
                 head={name:max(vector,key=vector.get) for name,vector in prob.items()},
                 probs=prob,ip=round(rows[inside]['win'],7))
        return out,(line,models,code,p,weather)
