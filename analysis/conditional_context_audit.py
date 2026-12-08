"""Research-only conditional finishing probability audit with prior-day context."""
import sys,json,sqlite3
from pathlib import Path
from collections import defaultdict,deque
from datetime import date
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import ORD
dbpath,expath,frozenpath,priorpath=sys.argv[1:]
z=np.load(frozenpath,allow_pickle=False);c=np.load(priorpath,allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
n=len(keys);assert n==len(set(keys))==24078
days=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
train=days<'2026-09-01';dev=(days>='2026-09-01')&(days<'2026-10-01');test=days>='2026-10-01'
assert (train.sum(),dev.sum(),test.sum())==(9730,4553,9795)
y=ORD[z['truth3t'],0];truth=z['truth3t'];a=ORD[:,0];ii=np.arange(n)
q=c['q3t'].astype(float);q/=q.sum(axis=1,keepdims=True)
prior=np.stack([q[:,a==l].sum(axis=1) for l in range(6)],axis=1)
entries=defaultdict(dict);finishes=defaultdict(dict);ex=defaultdict(dict)
bad=set();badf=set();bade=set()
def insert(rows,bad,k,l,val):
    if l in rows[k] and rows[k][l]!=val:bad.add(k)
    rows[k][l]=val
def num(x):
    try:
        f=float(x)
        return f if np.isfinite(f) else None
    except (TypeError,ValueError):return None
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for d,v,r,l,reg,nat,loc,m,b in db.execute("SELECT DISTINCT day,venue,race,lane,registration,national,local,motor_rate,boat_rate FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        insert(entries,bad,(d,v,r),l,(reg,num(nat),num(loc),num(m),num(b)))
    for d,v,r,l,reg,f,course,st in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,course,start FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        try:f=int(f);course=int(course)
        except (TypeError,ValueError):continue
        if f not in range(1,7) or course not in range(1,7):continue
        st=num(st)
        if st is not None and not 0<=st<=.5:st=None
        insert(finishes,badf,(d,v,r),l,(reg,f,course,st))
with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
    for d,v,r,l,reg,t in db.execute("SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition"):
        t=num(t)
        if t is not None and 5<t<9:insert(ex,bade,(d,v,r),l,(reg,t))
lanes=set(range(1,7))
def valid(k):
    row=entries.get(k,{})
    return k not in bad and set(row)==lanes and all(x[0] for x in row.values()) and len({x[0] for x in row.values()})==6
def verified(k):
    f=finishes[k]
    return valid(k) and k not in badf and set(f)==lanes and {x[1] for x in f.values()}==lanes and all(f[l][0]==entries[k][l][0] for l in lanes)
def exhibition(k):
    row=ex.get(k,{})
    return valid(k) and k not in bade and set(row)==lanes and all(row[l][0]==entries[k][l][0] for l in lanes)
byday=defaultdict(list);request=defaultdict(list)
for k in finishes:
    if verified(k):byday[k[0]].append(k)
for i,k in enumerate(keys):request[k[0]].append(i)
H=defaultdict(deque);L=defaultdict(deque)
G=defaultdict(deque);GV=defaultdict(deque);GN=defaultdict(deque)
guard_count=0;guard_st_count=0
# features are candidate-specific; historic actual starts are never current inputs.
S=np.zeros((n,6,12));E=np.zeros((n,6,8));M=np.zeros((n,6,8));R=np.zeros((n,6,8));D=np.zeros((n,6,49));G0=np.zeros((n,6,8))
identity=np.zeros(n,bool);exok=np.zeros(n,bool)
def trim(h,t,span=90):
    while h and h[0][0]<t-span:h.popleft()
    return list(h)
def avg(h,f,prior=12):return sum(f(x) for x in h)/(len(h)+prior)
for day in sorted(set(byday)|set(request)):
    t=date.fromisoformat(day).toordinal()
    for i in request[day]:
        k=keys[i]
        if not valid(k):continue
        identity[i]=True
        row=entries[k];hlist=[]
        for l in range(1,7):
            reg,nat,loc,m,b=row[l];h=trim(H[reg],t);hlist.append(h);hl=[x for x in h if x[1]==l]
            hs=[x for x in h if x[4] is not None];hls=[x for x in hl if x[4] is not None]
            short=[x for x in hs if x[0]>=t-14]
            local=trim(L[reg,k[1]],t)
            S[i,l-1,:6]=[avg(hs,lambda x:(.17-x[4])*10),avg(hls,lambda x:(.17-x[4])*10),avg(short,lambda x:(.17-x[4])*10),avg(hs,lambda x:abs(.17-x[4])*10),np.log1p(len(hs))/5,np.log1p(len(hls))/5]
            R[i,l-1,:5]=[avg(hl,lambda x:float(x[2]==1)-(0.55 if l==1 else .12)),avg(local,lambda x:(3.5-x[2])/3),avg(h,lambda x:(3.5-x[2])/3),avg(hl,lambda x:(3.5-x[2])/3),np.log1p(len(hl))/5]
            M[i,l-1,:4]=[(nat-5)/2 if nat is not None else 0,(loc-5)/2 if loc is not None else 0,(m-35)/20 if m is not None else 0,(b-35)/20 if b is not None else 0]
        # Prior actual-course histories, queried by CURRENT scheduled lane only.
        # A guard proxy is the frequency that a boat in an outer actual course won
        # when this rider occupied a given course; it is not causal defense ability.
        for l in range(1,7):
            reg=row[l][0]
            hist=trim(G[reg,l],t);loc_hist=trim(GV[k[1],l],t);nat_hist=trim(GN[l],t)
            # course-specific national and venue reference, shrunk to national.
            natp=(sum(x[1] for x in nat_hist)+10*(6-l)/6)/(len(nat_hist)+10)
            locp=(sum(x[1] for x in loc_hist)+40*natp)/(len(loc_hist)+40)
            gap=(sum(x[1] for x in hist)+16*locp)/(len(hist)+16)-locp
            lane1p=(sum(x[2] for x in loc_hist)+20*.55)/(len(loc_hist)+20)
            lane1gap=(sum(x[2] for x in hist)+16*lane1p)/(len(hist)+16)-lane1p
            known=[x for x in hist if x[3] is not None]
            ahead=[x for x in known if x[3]>=0];behind=[x for x in known if x[3]<0]
            ap=(sum(x[1] for x in ahead)+12*locp)/(len(ahead)+12)-locp
            bp=(sum(x[1] for x in behind)+12*locp)/(len(behind)+12)-locp
            G0[i,l-1]=[gap,lane1gap,avg(known,lambda x:x[3]*10),ap,bp,np.log1p(len(hist))/5,np.log1p(len(known))/5,locp]
            guard_count+=bool(hist);guard_st_count+=bool(known)
        # history of lane-1 rider losing when starting from lane 1; all before date.
        inner=[x for x in hlist[0] if x[1]==1]
        loss=[x for x in inner if x[2]!=1 and x[4] is not None]
        win=[x for x in inner if x[2]==1 and x[4] is not None]
        r0=avg(inner,lambda x:float(x[2]!=1)-.45)
        lossst=avg(loss,lambda x:(x[4]-.17)*10);winst=avg(win,lambda x:(x[4]-.17)*10)
        for l in range(6):
            s=S[i,l,0];s0=S[i,0,0]
            S[i,l,6:]=[s-s0,s-S[i,l-1,0] if l else 0,s-S[i,l+1,0] if l<5 else 0,s-S[i,:,0].mean(),(s-s0)*R[i,0,0],(s-s0)*float(l>0)]
            R[i,l,5:]=[r0*float(l==0),lossst*float(l==0),winst*float(l==0)]
        M[i,:,4:]=M[i,:,:4]-M[i,0,:4]
        if exhibition(k):
            exok[i]=True
            et=np.array([ex[k][l][1] for l in range(1,7)])
            speed=(et.mean()-et)/.1
            for l in range(6):
                E[i,l]=[speed[l],speed[l]-speed[0],speed[l]-speed[l-1] if l else 0,speed[l]-speed[l+1] if l<5 else 0,(et>et[l]).sum()/5,speed[l]*S[i,l,0],speed[l]*M[i,l,2],1]
        # Candidate-relative context: nearest inside/outside boat, all inner boats,
        # and the historical course-2/3 proxies with present relative start strength.
        for l in range(6):
            g=G0[i];s=S[i,:,0];e=E[i,:,0]
            inside=g[:l].mean(axis=0) if l else np.zeros(8)
            outside=g[l+1:].mean(axis=0) if l<5 else np.zeros(8)
            prev=g[l-1] if l else np.zeros(8)
            nxt=g[l+1] if l<5 else np.zeros(8)
            pressure=np.array([(s[l]-s[j])*g[j,0] for j in range(6) if j!=l])
            gate2=g[1];gate3=g[2]
            # Course 2/3 proxy interacts with candidate being inside/outside and
            # the difference in its known prior ST and historical exhibition speed.
            x=[g[l,0],g[l,1],g[l,2],g[l,3],g[l,4],g[l,5],g[l,6],g[l,7]]
            x+=list(inside)+list(outside)+list(prev)+list(nxt)
            x += [float(l>1)*gate2[0],float(l>2)*gate3[0],
                  (s[l]-s[1])*gate2[0],(s[l]-s[2])*gate3[0],
                  (e[l]-e[1])*gate2[0],(e[l]-e[2])*gate3[0],
                  pressure.mean(),float(l>1)*gate2[3],float(l>2)*gate3[3]]
            D[i,l]=x
    # only update histories once all current-date feature rows are complete.
    for k in byday[day]:
        row=finishes[k]
        # Unique actual course mapping is required for historical proxy labels.
        actual={x[2]:x for x in row.values()}
        if set(actual)==lanes and len(actual)==6:
            wc=next(x[2] for x in row.values() if x[1]==1)
            for course,x in actual.items():
                reg,f,_,st=x
                outer=actual.get(course+1)
                gap=outer[3]-st if outer is not None and outer[3] is not None and st is not None else None
                # Observed results are never used before all requests of their date.
                event=(t,float(wc>course),float(wc==1),gap)
                G[reg,course].append(event);GV[k[1],course].append(event);GN[course].append(event)
        for l,(reg,f,course,st) in row.items():
            h=(t,l,f,course,st)
            H[reg].append(h);L[reg,k[1]].append(h)
assert identity.sum()>.95*n and exok.sum()>.90*n
def soft(x):return np.exp(x-logsumexp(x,axis=1,keepdims=True))
def fit(F,pen):
    # Center each feature over six candidate boats to learn relative rather than race-wide strength.
    F=F-F.mean(axis=1,keepdims=True)
    scale=np.maximum(np.sqrt(np.mean(F[train]**2,axis=(0,1))),.05)
    X=np.clip(F/scale,-8,8);X[~identity]=0
    logp=np.log(prior.clip(1e-15))
    xx=X[train];ll=logp[train];yy=y[train];rr=np.arange(len(yy))
    def obj(w):
        p=soft(ll+xx@w);loss=-np.log(p[rr,yy].clip(1e-15)).mean()
        p[rr,yy]-=1
        return loss+pen*np.dot(w,w),np.einsum('nl,nld->d',p,xx)/len(yy)+2*pen*w
    res=minimize(obj,np.zeros(X.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10})
    assert res.success,res.message
    return soft(logp+X@res.x)
models={'O4_frozen':prior}
for name,F in [('prior_start',S),('course_context',D),('start_context',np.concatenate([S,D],axis=2)),('full_context',np.concatenate([S,R,M,E,D],axis=2))]:
    for pen in (.01,.05):models[f'{name}_{pen}']=fit(F,pen)
# Q first-stage model selection by September log loss, not by evaluation outcomes.
def firstloss(p,mask):
    j=ii[mask];return float(-np.log(p[j,y[j]].clip(1e-15)).mean())
first_name=min(models,key=lambda k:firstloss(models[k],dev))
f1=models[first_name]
assert np.allclose(f1.sum(axis=1),1)
joint=np.zeros((n,6,6,6))
aa,bb,cc=ORD.T
joint[:,aa,bb,cc]=q
p12=joint.sum(axis=3)
p2=np.divide(p12,prior[:,:,None],out=np.zeros_like(p12),where=prior[:,:,None]>0)
p3=np.divide(joint,p12[:,:,:,None],out=np.zeros_like(joint),where=p12[:,:,:,None]>0)
orders=ORD[truth]
lan=np.arange(6)
# Compact pre-race context; prior date histories, retrospective exhibition,
# equipment and course proxies. Current finish only supplies training targets.
families={'start_course':np.concatenate([S[:,:,[0,1,2,3,6,7,8]],D[:,:,[0,1,2,3,4,8,16,24,32,40,41,42,43]]],axis=2),
'full':np.concatenate([S[:,:,[0,1,2,3,6,7,8]],D[:,:,[0,1,2,3,4,8,16,24,32,40,41,42,43]],E[:,:,[0,1,2,3,4,5]],M[:,:,[0,1,2,3,4,6]],R[:,:,[0,1,2,3,5,6]]],axis=2)}
def features(F,ix,prev):
    st=F[ix]
    blocks=[st]
    for a in prev:
        h=st[np.arange(len(ix)),a]
        diff=st-h[:,None,:]
        gap=(lan[None,:]-a[:,None])/5
        blocks.extend([diff,st*h[:,None,:],gap[:,:,None]*st,gap[:,:,None]*h[:,None,:]])
    if len(prev)==2:
        lo=np.minimum(prev[0],prev[1]);hi=np.maximum(prev[0],prev[1])
        blocks.append(((lan[None,:]>lo[:,None])&(lan[None,:]<hi[:,None]))[:,:,None].astype(float))
    return np.concatenate(blocks,axis=2)
def getp(ix,prev):
    return p2[ix,prev[0]] if len(prev)==1 else p3[ix,prev[0],prev[1]]
def center(X,valid):
    return X-(X*valid[:,:,None]).sum(axis=1,keepdims=True)/valid.sum(axis=1)[:,None,None]
def trainstage(F,stage,pen):
    ix=ii[train];prev=[orders[ix,j] for j in range(stage)]
    target=orders[ix,stage];rr=np.arange(len(ix))
    base=getp(ix,prev);valid=base>0
    X=center(features(F,ix,prev),valid)
    scale=np.maximum(np.sqrt((X**2*valid[:,:,None]).sum(axis=(0,1))/valid.sum()),.05)
    X=np.clip(X/scale,-8,8)
    lp=np.where(valid,np.log(base.clip(1e-15)),-np.inf)
    def obj(w):
        logits=lp+X@w;norm=logsumexp(logits,axis=1);r=np.exp(logits-norm[:,None])
        r[rr,target]-=1
        return float(np.mean(norm-logits[rr,target])+pen*np.dot(w,w)),np.einsum('nl,nld->d',r,X,optimize=True)/len(ix)+2*pen*w
    res=minimize(obj,np.zeros(X.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9})
    assert res.success,res.message
    return res.x,scale
def infer(F,ix,prev,par):
    base=getp(ix,prev)
    if par is None:return base
    valid=base>0;w,scale=par
    X=np.clip(center(features(F,ix,prev),valid)/scale,-8,8)
    return soft(np.where(valid,np.log(base.clip(1e-15))+X@w,-np.inf))
def build(F,par2,par3):
    out=np.zeros((n,120))
    for start in range(0,n,512):
        ix=ii[start:start+512];nn=len(ix)
        r2=np.zeros((nn,6,6));r3=np.zeros((nn,6,6,6))
        for a in range(6):
            prev=[np.full(nn,a)]
            r2[:,a,:]=infer(F,ix,prev,par2)
            for b in range(6):
                if a!=b:r3[:,a,b,:]=infer(F,ix,prev+[np.full(nn,b)],par3)
        out[ix]=f1[ix][:,aa]*r2[:,aa,bb]*r3[:,aa,bb,cc]
    assert np.isfinite(out).all() and np.allclose(out.sum(axis=1),1)
    return out
candidates={'O4_frozen':q,'Q_first':q*f1[:,aa]/prior[:,aa]}
# Fit with fixed regularizers, no evaluation-period or payout selection.
for label,F in families.items():
    for pen in (.01,.05):
        par2=trainstage(F,1,pen);par3=trainstage(F,2,pen)
        candidates[f'{label}_{pen}_joint']=build(F,par2,par3)
        if pen==.05:
            candidates[f'{label}_{pen}_second']=build(F,par2,None)
            candidates[f'{label}_{pen}_third']=build(F,None,par3)
def stats(p,mask):
    j=ii[mask];w=y[j];a=p[j];t=a.argmax(axis=1);actual=a[np.arange(len(j)),truth[j]]
    first=np.stack([a[:,aa==l].sum(axis=1) for l in range(6)],axis=1)
    firsttrue=first[np.arange(len(j)),w]
    second=np.zeros((len(j),6,6))
    for l in range(6):
        for m in range(6):
            second[:,l,m]=a[:,(aa==l)&(bb==m)].sum(axis=1)
    pair=second[np.arange(len(j)),w,orders[j,1]]
    return dict(n=len(j),first_logloss=float(-np.log(firsttrue.clip(1e-15)).mean()),second_conditional_logloss=float(-np.log((pair/firsttrue).clip(1e-15)).mean()),third_conditional_logloss=float(-np.log((actual/pair).clip(1e-15)).mean()),order_logloss=float(-np.log(actual.clip(1e-15)).mean()),first_accuracy_pct=100*float((first.argmax(axis=1)==w).mean()),order_accuracy_pct=100*float((t==truth[j]).mean()),lane1_joint_pct=100*float((aa[t]==0).mean()),hits=int((t==truth[j]).sum()))
results={k:{'selection':stats(p,dev),'evaluation':stats(p,test)} for k,p in candidates.items()}
chosen=min(candidates,key=lambda k:results[k]['selection']['order_logloss'])
best=candidates[chosen]
j=ii[test];base=candidates['Q_first']
delta=np.log(base[j,truth[j]].clip(1e-15))-np.log(best[j,truth[j]].clip(1e-15))
dates=sorted(set(days[j]));blocks=np.array([[delta[days[j]==d].sum(),(days[j]==d).sum()] for d in dates]);rng=np.random.default_rng(20261208);boot=blocks[rng.integers(0,len(dates),(2000,len(dates)))].sum(axis=1)
out=dict(n=n,selected_first=first_name,selected=chosen,models=results,strata={label:{k:stats(p,test&mask) for k,p in [('O4_frozen',q),('Q_first',base),('selected',best)]} for label,mask in [('lane1',y==0),('lanes2_3',(y>=1)&(y<=2)),('lanes4_6',y>=3)]},paired_order_logloss_delta_ci95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),limitations=['historical retrospective exhibition timestamp not established','actual predecessors used only for training targets, all hypothetical predecessor contexts enumerated at inference','guard proxy not measured defensive skill','same previously explored historical cohort; no prospective evidence','no odds or payouts, no wagering or production changes'])
Path('conditional-context-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('conditional-context-probabilities.npz',keys=z['keys'],q3t=best.astype(np.float32))
print(json.dumps(out,ensure_ascii=False))
