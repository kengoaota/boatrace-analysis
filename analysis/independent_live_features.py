"""Common exact feature adapter for the frozen A-H historical research models."""
from collections import defaultdict
from datetime import date
import numpy as np
from itertools import permutations
ORD=np.array(list(permutations(range(6),3)))
def rel(a):return np.concatenate([a,a-a.mean(axis=0,keepdims=True)],axis=1)
def base(boats,v):
    rows=[]
    for l in range(1,7):
        reg,g,n,local,m,b=boats[l]
        lane=np.eye(6)[l-1];grade=[g==a for a in ('A1','A2','B1')]
        rate=[(n-5)/2,((local or n)-n)/2,(m-35)/20 if m else 0,(b-35)/20 if b else 0]
        rows.append(np.r_[lane,grade,rate,np.outer(np.eye(24)[v-1],lane).ravel(),(l-3.5)*rate[0],(l-3.5)*rate[2]])
    return np.asarray(rows,float)
def indices(state):
    x=defaultdict(list);xl=defaultdict(list);h=defaultdict(list);hl=defaultdict(list);pair=defaultdict(list);s=defaultdict(list);sl=defaultdict(list)
    for t,v,r,boats in state['exhibitions']:
        mean=sum(z[2] for z in boats)/6
        for lane,reg,et in boats:
            row=(t,(mean-et)/.1);x[reg].append(row);xl[reg,v].append(row)
    for t,v,r,boats in state['finishes']:
        for lane,reg,f,st in boats:
            row=(t,f,lane,st);h[reg].append(row);hl[reg,v].append(row)
        ordered=sorted(boats,key=lambda z:z[2])
        for i,a in enumerate(ordered):
            for b in ordered[i+1:]:pair[tuple(sorted((a[1],b[1])))].append((t,a[1]))
    for t,v,r,boats in state['short']:
        for lane,reg,win,trio in boats:
            row=(t,win,trio);s[reg].append(row);sl[reg,lane].append(row)
    return x,xl,h,hl,pair,s,sl
def build(boats,v,times,idx,t):
    x=base(boats,v);ex=np.asarray(times,float);raw=(ex.mean()-ex)/.1
    z=-np.clip((ex-ex.mean())/max(ex.std(),.04),-2.5,2.5)
    rank=.5-((ex[:,None]>ex[None,:]).sum(axis=1)+.5*((ex[:,None]==ex[None,:]).sum(axis=1)-1))/5
    shape=np.stack([z,raw,rank,z*np.abs(z)],axis=1)
    xp,xl,hh,hl,pairs,ss,sl=idx;past=[];hist=[];short=[]
    def window(seq,span):return [a for a in seq if t-span<=a[0]<t]
    def f(seq,days):
        a=window(seq,days);n=len(a);st=[z[3] for z in a if z[3] is not None]
        return [sum(3.5-z[1] for z in a)/(n+12),sum((z[1]<=3)-.5 for z in a)/(n+12),sum((z[1]==1)-1/6 for z in a)/(n+12),sum(.17-z for z in st)/(len(st)+12)*10,np.log1p(n)/5]
    def sf(seq,days):
        a=window(seq,days);n=len(a)
        return [sum(z[1]-1/6 for z in a)/(n+12),sum(z[2]-.5 for z in a)/(n+12),np.log1p(n)/5]
    for l in range(1,7):
        reg=boats[l][0];a=window(xp[reg],14);b=window(xl[reg,v],14)
        av=sum(z[1] for z in a)/(len(a)+12);bv=sum(z[1] for z in b)/(len(b)+12)
        past.append([av,bv,raw[l-1]-av,raw[l-1]-bv,np.log1p(len(a))/5])
        wins=0.;n=0
        for opp in [a[0] for a in boats.values() if a[0]!=reg]:
            q=window(pairs[tuple(sorted((reg,opp)))],90);wins+=sum((z[1]==reg)-.5 for z in q);n+=len(q)
        hist.append(f(hh[reg],30)+f(hh[reg],90)+f(hl[reg,v],90)+[wins/(n+15)])
        short.append(sf(ss[reg],7)+sf(ss[reg],30)+sf(ss[reg],90)+sf(sl[reg,l],90))
    past=np.asarray(past);hist=np.asarray(hist);short=np.asarray(short)
    x=np.concatenate([x,shape,past,past-past.mean(axis=0,keepdims=True)],axis=1)
    lane=x[:,:6];rates=x[:,9:13]
    assert x.shape==(6,173)
    return {'A_current14':x,'B_skill_course':np.concatenate([lane,x[:,6:11],rel(short[:,9:12])],axis=1),'C_exhibition':np.concatenate([lane,shape,rel(past)],axis=1),'D_equipment':np.concatenate([lane,rel(rates[:,2:4]),x[:,158:159]],axis=1),'E_venue':np.concatenate([lane,x[:,13:157]],axis=1),'F_recent_form':np.concatenate([lane,rel(hist),rel(short)],axis=1),'G_independent_positions':np.concatenate([lane,x[:,6:13],rel(rates),shape,rel(past),rel(hist),rel(short),np.broadcast_to(np.eye(24)[v-1],(6,24))],axis=1)}
def predict(features,weights,models):
    result={};i,j,k=ORD.T
    for name,w in weights.items():
        z=np.exp(np.clip(np.asarray(w)@features[name].T,-30,30))
        q=z[0,i]/z[0].sum();q*=z[1,j]/(z[1].sum()-z[1,i]);q*=z[2,k]/(z[2].sum()-z[2,i]-z[2,j]);result[name]=q
    z=features['G_independent_positions']
    pp=[m.predict_proba(z)[:,1].clip(1e-8,1) for m in models]
    q=pp[0][i]*pp[1][j]*pp[2][k];q/=q.sum();result['G_independent_positions']=q
    result['H_ensemble']=np.mean(list(result.values()),axis=0)
    for q in result.values():
        if q.shape!=(120,) or not np.isfinite(q).all() or not np.isclose(q.sum(),1):raise ValueError('invalid ordered distribution')
    return result
