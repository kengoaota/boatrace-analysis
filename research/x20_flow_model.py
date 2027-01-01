"""Race context for 2nd and 3rd. Entirely independent of the result being predicted."""
from collections import defaultdict,Counter
from math import log,exp
from x20_order_choice import Choice
from x20_turn_model import E,S,M,Z,O,clip,norm,method

def marginal(dist,n):
    out=Counter()
    for t,p in sorted(dist.items()):out[t[:n]]+=p
    return out


class Courses:
    """Check the same winning course in pre-December K records. Pool sparse cells."""
    def __init__(self,training):
        self.path=defaultdict(Counter)
        self.profile=defaultdict(Counter)
        for v,style,places,ids in training:
            m=method(style) or O
            i,j,h=(places.index(x) for x in (1,2,3))
            for where in ('*',v):
                for condition in ('any',m):
                    stats=self.path[where,i,condition]
                    stats[j,h]+=1
                    stats['n']+=1
            for c,pid in enumerate(ids):
                if c==i:continue
                for who in ('*',pid):
                    for kind in ('any',m):
                        z=self.profile[who,c,kind]
                        z['n']+=1
                        z[places[c]]+=1
                        z['out']+=places[c]>3

    def factors(self,v,i,j,h,mix):
        def cell(place,tag,prior,size):
            c=self.path[place,i,tag]
            return (c[j,h]+size*prior)/(c['n']+size)
        base=cell('*','any',.05,60)
        usual=cell(v,'any',base,120)
        joint=0.
        for tag,p in mix.items():
            national=cell('*',tag,base,90)
            joint+=p*cell(v,tag,national,100)
        return clip(log(joint/usual),1.2),clip(log(usual/base),.7)

    def form(self,pid,c,tag,place):
        if not pid:return 0.
        def effect(condition,pseudo):
            total,n=0.,0.
            for j in range(6):
                pop=self.profile.get(('*',j,condition),{})
                rider=self.profile.get((pid,j,condition),{})
                rate=(pop.get(place,0)+1)/(pop.get('n',0)+4)
                actual=rider.get('n',0)
                residual=rider.get(place,0)-rate*actual
                total+=residual
                n+=actual
                if c==j:local,count=residual,actual
            return (local+14*total/(n+pseudo))/(count+14)
        return clip(5*(effect('any',25)+.6*effect(tag,25)),1.)


class Follow:
    def __init__(self,courses):
        self.courses=courses
        self.fits=[Choice(19,ridge=90.),Choice(19,ridge=90.)]

    def finish(self):
        for model in self.fits:model.finish()

    def observe(self,train):
        for model,(frame,winner) in zip(self.fits,train):
            model.add(frame,winner)

    def predict(self,q,v):
        line=q['line']
        row=q['f']['rows']
        x=q['x']
        ip=row[line[0]]['win']
        src=dict(sorted(q['dist'].items()))
        pos={a:i for i,a in enumerate(line)}
        mix={a:({E:.94,O:.06} if i==0 else row[a]['moves']['player']) for i,a in enumerate(line)}
        focus={a:max(mix[a],key=mix[a].get) for a in line}
        id_for=lambda a:x['entry'][a][0] if x['entry'] else None
        hist={(a,m,p):self.courses.form(id_for(a),pos[a],m,p) for a in line
              for m in set(focus.values()) for p in [2,3,'out']}
        weather=x.get('weather')
        wind=clip((weather[0]-3)/3,1.5) if weather else 0
        wave=clip((weather[1]-3)/4,1.5) if weather else 0
        book=x.get('book')
        prices={t:1/book[t] for t in src} if book else src
        # A conditional change must conserve each possible winner's total.
        effect={}
        local={}
        for t in src:
            i,j,h=map(pos.get,t)
            effect[t],local[t]=self.courses.factors(v,i,j,h,mix[t[0]])
        path={t:p*exp(effect[t]+.4*local[t]) for t,p in src.items()}
        fields=[{},{}]
        prob={}
        for level in (1,2):
            base=marginal(src,level+1)
            price=marginal(prices,level+1)
            route=marginal(path,level+1)
            adjust=marginal({t:p*exp(local[t]) for t,p in src.items()},level+1)
            for prefix in sorted({t[:level] for t in src}):
                a=prefix[0]
                head=pos[a]
                tag=focus[a]
                followers=[b for b in line if b not in prefix]
                frame={}
                def cond(weights):
                    return norm({b:weights[prefix+b] for b in followers})
                regular,mkt,routed,home=map(cond,(base,price,route,adjust))
                for b in followers:
                    j=pos[b]
                    hold=float(j==0)
                    outer=float(j>head)
                    near=float(j==head+1)
                    risky=max(0.,min(1.,(.6-ip)/.2))
                    p=regular[b]
                    trail=clip(log(routed[b]/p),1.)
                    odds=clip(log(mkt[b]/p),1.2)
                    prior=hist[b,tag,level+1]
                    gap=clip((row[a]['st']-row[b]['st'])/.04,2.)
                    sharp=mix[a].get(M,0.)
                    values=(hold,outer,near,trail,odds,clip(log(home[b]/p),.7),
                            prior,hist[b,tag,'out'],gap,hold*sharp,outer*sharp,
                            near*sharp,risky*hold,risky*odds,risky*outer,wind*outer,
                            wave*hold,wind*gap,float(not x['entry'])*hold)
                    frame[b]=(p,values)
                fields[level-1][prefix]=frame
                prob[prefix]=self.fits[level-1].prob(frame)
        first=marginal(src,1)
        byhead=marginal(path,1)
        pools={'prior':{},'second':{},'joint':{}}
        second=marginal(src,2)
        for t in src:
            a,b,c=t
            pair=first[a]*prob[a][b]
            pools['prior'][t]=path[t]*first[a]/byhead[a]
            pools['second'][t]=pair*src[t]/second[t[:2]]
            pools['joint'][t]=pair*prob[t[:2]][c]
        for pool in pools.values():
            assert all(abs(p-first[a])<1e-8 for a,p in marginal(pool,1).items())
        return pools,fields,mix
