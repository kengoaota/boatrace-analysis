"""Conditional finish models; no X20 probabilities or saved third-place ranks.
Only the evaluation harness handles budgets, past predictions and settlement.
"""
from collections import Counter,defaultdict
from itertools import permutations,groupby
from datetime import datetime
import math
import numpy as np
from x20_pairs_independent_20261227 import lanes,pairs,triples,order,prices,predict,normal

PREFIX=[[''],list(lanes),pairs]
def make_features(data,venue_history):
    # Race inputs are restricted at the caller. Entries are keyed by boat.
    en,ex,od2,od3=[data[k] for k in ('entry','ex','od2','od3')]
    two,three=prices(od2,od3)
    market=three or two
    first={i:sum(market.get(i+j,0) for j in lanes if i!=j) for i in lanes}
    pri=venue_history
    avg=sum(ex[i][0] for i in lanes)/6 if ex else 0
    base={}
    for i in lanes:
        n=int(i)
        a,b,c,d,f=en[i] if en else (5,35,'B1',35,50)
        speed,course=ex[i] if ex else (avg,n)
        win=(a-5);rank={'A1':1.,'A2':.5,'B1':0.,'B2':-.5}.get(c,0.)
        base[i]=[float(n==j) for j in range(1,6)]+[win,(b-35)/20,rank,(d-35)/12,(f-50)/12,
                 min(2.,max(-2.,(avg-speed)*10)),(n-int(course))/2,float(int(course)==1)-float(n==1)]
    X=[];choices=[]
    for stage,pp in enumerate(PREFIX):
        tensors=[];opts=[]
        for pre in pp:
            rows=[];avail=[i for i in lanes if i not in pre];opts.append(avail)
            for i in avail:
                diff=(int(i)-int(pre[0])) if pre else 0
                v=math.log((pri[stage][i]+12)/(sum(pri[stage].values())+72))
                r=base[i]+[v,float(diff==1),float(diff==-1),abs(diff)/4,float(pre[:1]=='1' and i=='2')]
                q=(first[i] if not pre else market.get(pre+i,0) if stage==1 else 1/od3[pre+i] if od3 else 0)
                rows.append(r+[math.log(q) if q else 0.])
            tensors.append(rows)
        matrix=np.asarray(tensors,dtype=float)
        X.append(matrix-matrix.mean(1,keepdims=True));choices.append(opts)
    return X,choices

def posterior(X,y,has_odds):
    # Ridge multinomial likelihood. Independent optimizations at each finish position.
    X=X if has_odds else X[:,:,:-1]
    d=X.shape[-1];reg=np.full(d,20.)
    anchor=np.zeros(d);anchor[:5]=[1.6,.75,.55,.4,.2]
    if has_odds:anchor[-1]=.75
    w=anchor.copy()
    if not len(y):return w
    target=X[np.arange(len(y)),y,:].sum(axis=0)
    def loss(v):
        a=X@v;mx=a.max(axis=1)
        return (mx+np.log(np.exp(a-mx[:,None]).sum(axis=1))).sum()-target@v+0.5*((v-anchor)**2*reg).sum()
    for _ in range(14):
        z=X@w;val=np.exp(z-z.max(axis=1,keepdims=True));p=val/val.sum(1,keepdims=True)
        mu=(p[:,:,None]*X).sum(axis=1)
        g=mu.sum(axis=0)-target+reg*(w-anchor)
        r=X-mu[:,None,:];A=(r*np.sqrt(p[:,:,None])).reshape(-1,d)
        step=np.linalg.solve(A.T@A+np.diag(reg),g)
        if np.max(np.abs(step))<1e-6:break
        f=loss(w);scale=1
        while scale>1/256 and loss(w-scale*step)>f:scale*=.5
        w-=scale*step
    return w

def distribution(X,choices,weights):
    mass={'':1.}
    for j,w in enumerate(weights):
        assert X[j].shape[-1]==19 and len(w) in [18,19]
        z=X[j][:,:,:len(w)]@w
        vals=np.exp(z-z.max(axis=1,keepdims=True));q=vals/vals.sum(1,keepdims=True)
        nxt={p+i:mass[p]*q[k,n] for k,p in enumerate(PREFIX[j]) for n,i in enumerate(choices[j][k])}
        mass=nxt
        if j==0:first=mass
        if j==1:pair=mass
    assert abs(sum(mass.values())-1)<1e-8
    assert max(abs(sum(mass[p+k] for k in lanes if k not in p)-pair[p]) for p in pairs)<1e-9
    return first,pair,mass

def walk(rows):
    # Fit once per midnight JST, excluding settlements not yet recorded then.
    log=[];hist=defaultdict(lambda:[Counter(),Counter(),Counter()])
    train=[[] for _ in range(3)];target=[[] for _ in range(3)];pending=[]
    out={}
    for day,group in groupby(rows,key=lambda e:e['day']):
        midnight=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        queue=[]
        for h in pending:
            if not h['settled'] or h['settled']>midnight:queue.append(h);continue
            assert h['day']<day and h['decision']<midnight
            for j,(mat,idx) in enumerate(h['example']):
                train[j].append(mat);target[j].append(idx);hist[h['v']][j][h['w'][j]]+=1
        pending=queue
        weights={'free':[],'fit':[]}
        for j in range(3):
            M=np.stack(train[j]) if train[j] else np.empty((0,6-j,19))
            for tag in weights:weights[tag].append(posterior(M,np.asarray(target[j],dtype=int),tag=='fit'))
        log.append([day,len(train[0]),[round(float(w[-1]),3) for w in weights['fit']]])
        for e in group:
            X,C=make_features({k:e[k] for k in ['entry','ex','od2','od3']},hist[e['v']])
            ans={tag:distribution(X,C,w) for tag,w in weights.items()}
            out[e['day'],e['k']]=ans
            # Store a training example only after this forecast. Queue until next day.
            ex=[]
            for j in range(3):
                ix=PREFIX[j].index(e['w'][:j]);ex.append((X[j][ix].copy(),C[j][ix].index(e['w'][j])))
            pending.append(dict(day=day,v=e['v'],decision=e['decision'],settled=e['settled'],example=ex,w=e['w']))
    return out,log
