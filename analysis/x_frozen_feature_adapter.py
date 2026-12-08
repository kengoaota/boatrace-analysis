"""X research feature adapter. Replays historical inputs only; no live publishing."""
from collections import defaultdict
from datetime import date
from itertools import combinations
import numpy as np
from scipy.special import logsumexp
from annual_order_audit import ORD
ORDER=np.asarray(ORD,int)
SETS=np.array(list(combinations(range(6),3)))
INC=(SETS[:,:,None]==np.arange(6)).any(1).astype(float)
MAP=(~(ORDER[:,:,None]==np.arange(6)).any(1))[:,SETS].all(2).astype(float)
GROUP=MAP.argmax(1)
GIDX=np.stack([np.flatnonzero(GROUP==i) for i in range(20)])
FEAT=np.eye(6)[ORDER].reshape(120,18)
def norm(a):
    return np.exp(a-logsumexp(a))
def index_history(records):
    """records: (ordinal, venue, race, six (lane, registration, finish, ST) rows).
    Caller must authenticate completeness and identity before supplying records."""
    h=defaultdict(list);p=defaultdict(list)
    for t,v,r,boats in records:
        for l,reg,f,st in boats:
            h[reg].append((t,l,f,st))
            for j,other,fo,_ in boats:
                if l!=j:p[reg,other].append((t,float(f>fo)-.5,float(f>3 and fo>3)-.2))
    return h,p
def build(regs,exhibition,idx,t):
    """Six registration IDs; exhibition [(time,ST),...] or None; strict prior dates."""
    assert len(regs)==6 and len(set(regs))==6
    h,p=idx;R=np.zeros((6,15));O=np.zeros((6,8));E=np.zeros((6,9))
    def avg(a,fn,prior):return sum(fn(x) for x in a)/(len(a)+prior)
    for i,reg in enumerate(regs):
        v=[]
        for w in (14,30,90):
            s=[x for x in h.get(reg,[]) if t-w<=x[0]<t]
            sl=[x for x in s if x[1]==i+1]
            ss=[x for x in s if x[3] is not None and 0<=x[3]<=.5]
            v += [np.log1p(len(s))/5,avg(s,lambda x:float(x[2]>3)-.5,12),avg(sl,lambda x:float(x[2]>3)-.5,8),avg(ss,lambda x:(x[3]-.17)*10,12),avg(s,lambda x:(x[2]-3.5)/3,12)]
        R[i]=v
        pp=[];cnt=[];joint=[]
        for j,other in enumerate(regs):
            if i==j:continue
            ph=[x for x in p.get((reg,other),[]) if t-180<=x[0]<t]
            pp.append(avg(ph,lambda x:x[1],6));cnt.append(np.log1p(len(ph))/4)
            joint.append(avg(ph,lambda x:x[2],6))
        O[i]=[np.mean(pp),min(pp),max(pp),np.mean(cnt),max(cnt),np.mean(joint),min(joint),max(joint)]
    if exhibition is not None:
        et=np.array([x[0] for x in exhibition]);st=np.array([x[1] if x[1] is not None else np.nan for x in exhibition])
        assert len(et)==6 and np.all((et>5)&(et<9))
        ok=np.isfinite(st)&(st>=0)&(st<=.5)
        for i in range(6):
            E[i]=[(et[i]-et.mean())/.1,(et[i]-et.min())/.1,(et<et[i]).sum()/5,(st[i]-.17)*10 if ok[i] else 0,float(ok[i]),float(np.isfinite(st[i]) and st[i]<0),1,(et[i]-et[i-1])/.1 if i else 0,(et[i]-et[i+1])/.1 if i<5 else 0]
    return R,O,E
def predict(g,features,venue,state):
    g=np.asarray(g,float);assert g.shape==(120,) and np.isfinite(g).all() and (g>=0).all()
    g=g/g.sum();q=g@MAP;assert (q>0).all()
    R,O,E=features
    ps={'G_reference':q}
    for name,a in [('X_recent',R),('X_opponents',O),('X_exhibition',E),('X_combined',np.concatenate([R,O,E],axis=1))]:
        f=np.concatenate([a,a-a.mean(0,keepdims=True)],axis=1)
        p=state['context_models'][name];f=np.clip(f/np.array(p['scale']),-8,8)
        ps[name]=norm(np.log(q.clip(1e-15))+(f@np.array(p['weights']))@INC.T)
    mean=np.mean(list(ps.values()),axis=0);w=np.asarray(state['venue_offsets'])
    marg=norm(np.log(mean.clip(1e-15))+(w[0]+w[venue])@INC.T)
    ps['venue_calibrated_mean']=marg
    cond=g/q[GROUP]
    ordered={}
    for name in ('order_60d_global','order_60d_venue'):
        w=np.asarray(state[name]);effect=w[0].copy()
        if len(w)>1:effect+=w[venue]
        score=np.log(cond.clip(1e-15))+effect@FEAT.T
        a=score[GIDX];out=np.empty(120)
        out[GIDX.ravel()]=(np.exp(a-logsumexp(a,axis=1,keepdims=True))*marg[:,None]).ravel()
        assert np.allclose(out@MAP,marg,atol=1e-9) and np.isclose(out.sum(),1)
        ordered[name]=out
    return ps,ordered
