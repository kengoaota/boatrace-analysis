"""Research-only conditional probability mixtures with chronological calibration."""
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
WINDOWS=(14,30,60,90)
W={w:np.zeros((n,6,12),np.float32) for w in WINDOWS}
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
            for window in WINDOWS:
                w=[x for x in h if x[0]>=t-window];wl=[x for x in w if x[1]==l];ws=[x for x in w if x[4] is not None];wls=[x for x in wl if x[4] is not None]
                W[window][i,l-1]=[np.log1p(len(w)),np.log1p(len(wl)),avg(w,lambda x:float(x[2]==1)),avg(w,lambda x:float(x[2]<=3)),avg(w,lambda x:(3.5-x[2])/3),avg(wl,lambda x:float(x[2]==1)),avg(wl,lambda x:float(x[2]<=3)),avg(wl,lambda x:(3.5-x[2])/3),avg(ws,lambda x:(.17-x[4])*10),avg(wls,lambda x:(.17-x[4])*10),avg(ws,lambda x:abs(x[4]-.17)*10),np.log1p(len(ws))]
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

from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
orders=ORD[truth];aa,bb,cc=ORD.T
lan=np.arange(6)
# Direct models do not consume frozen model probabilities as inputs.
# Frozen Q is a reference only, and may be retained if no improvement.
static=np.concatenate([M[:,:,:4],E[:,:,:5],np.broadcast_to(np.eye(6)[None,:,:],(n,6,6)),np.broadcast_to(np.eye(24)[venues-1,None,:],(n,6,24))],axis=2)
def makefield(window):
    w=W[window]
    adj=np.zeros((n,6,2),np.float32)
    adj[:,1:,0]=w[:,1:,8]-w[:,:-1,8]
    adj[:,:-1,1]=w[:,:-1,8]-w[:,1:,8]
    return np.concatenate([static,w,w-w.mean(axis=1,keepdims=True),w-w[:,:1],adj],axis=2).astype(np.float32)
def multifield(trends):
    blocks=[static]
    for w in WINDOWS:
        x=W[w];blocks.extend([x,x-x.mean(axis=1,keepdims=True),x-x[:,:1]])
    if trends:
        # Shrunk historical rates can change with sample size; include counts
        # and contrast shorter and longer windows, never current outcome.
        for a,b in [(14,30),(14,90),(30,60),(60,90)]:
            diff=W[a]-W[b]
            blocks.extend([diff,diff-diff.mean(axis=1,keepdims=True)])
        blocks.extend([S[:,:,[0,1,2,3,6,7,8]],D[:,:,[0,1,2,3,4,8,16,24,32,40,41,42,43]]])
    return np.concatenate(blocks,axis=2).astype(np.float32)
def features(F,ix,prev):
    st=F[ix];blocks=[st]
    valid=np.ones((len(ix),6),bool)
    for a in prev:
        # Only non-venue continuous context relative to assumed predecessors.
        h=st[np.arange(len(ix)),a,:15]
        gap=(lan[None,:]-a[:,None])[:,:,None]/5
        blocks.extend([st[:,:,:15]-h[:,None,:],gap])
        valid[np.arange(len(ix)),a]=False
    return np.concatenate(blocks,axis=2).astype(np.float32),valid
def trainstage(F,stage):
    ix=ii[train];prev=[orders[ix,j] for j in range(stage)]
    X,mask=features(F,ix,prev)
    labels=(lan[None,:]==orders[ix,stage,None])
    assert np.all(labels.sum(axis=1)==1) and np.all(labels[~mask]==0)
    clf=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.07,l2_regularization=8,early_stopping=False,random_state=20261208)
    with threadpool_limits(limits=1):clf.fit(X[mask],labels[mask])
    return clf
def infer(clf,F,ix,prev):
    X,mask=features(F,ix,prev)
    out=np.zeros(mask.shape)
    with threadpool_limits(limits=1):out[mask]=clf.predict_proba(X[mask])[:,1].clip(1e-10)
    return out/out.sum(axis=1,keepdims=True)
def firstscore(p,mask):
    j=ii[mask];t=p[j,y[j]]
    return dict(n=len(j),logloss=float(-np.log(t).mean()),accuracy_pct=100*float((p[j].argmax(axis=1)==y[j]).mean()),lane1_argmax_pct=100*float((p[j].argmax(axis=1)==0).mean()))

from scipy.optimize import minimize_scalar
def build(F):
    m1=trainstage(F,0);m2=trainstage(F,1);m3=trainstage(F,2)
    joint=np.zeros((n,120))
    for start in range(0,n,512):
        ix=ii[start:start+512];nn=len(ix)
        p1=infer(m1,F,ix,[]);r2=np.zeros((nn,6,6));r3=np.zeros((nn,6,6,6))
        for a in range(6):
            prev=[np.full(nn,a)]
            r2[:,a,:]=infer(m2,F,ix,prev)
            for b in range(6):
                if a!=b:r3[:,a,b,:]=infer(m3,F,ix,prev+[np.full(nn,b)])
        joint[ix]=p1[:,aa]*r2[:,aa,bb]*r3[:,aa,bb,cc]
    assert np.isfinite(joint).all() and np.allclose(joint.sum(axis=1),1)
    return joint

from scipy.optimize import minimize
t1=build(multifield(False))
t2=build(multifield(True))
P=np.stack([q,t1,t2],axis=1)
Y=P[ii,:,truth]
assert Y.shape==(n,3) and np.isfinite(P).all()
# Only forecast-time model disagreement, marginal probabilities and venue.
f=np.stack([q[:,aa==l].sum(axis=1) for l in range(6)],axis=1)
confidence=np.digitize(f[:,0],[.4,.6])
disagreement=np.argmax(q,axis=1)!=np.argmax(t1,axis=1)
condition=confidence*2+disagreement.astype(int)
groups={'global':np.zeros(n,int),'venue':venues,'condition':condition,'venue_condition':venues*6+condition}
early=dev&(days<'2026-09-16');late=dev&~early
assert early.sum()>1000 and late.sum()>1000
def solve(mask,center=None,strength=0):
    x=Y[mask];count=len(x)
    if not count:
        return center.copy()
    start=np.array([.8,.1,.1]) if center is None else center.copy()
    prior=start if center is None else center
    def objective(w):
        p=np.maximum(x@w,1e-15)
        return float(-np.log(p).mean()+strength/max(count,1)*np.sum((w-prior)**2)), -(x/p[:,None]).mean(axis=0)+2*strength/max(count,1)*(w-prior)
    opt=minimize(objective,start,jac=True,bounds=[(0,1)]*3,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(3)}],method='SLSQP',options={'maxiter':100,'ftol':1e-11})
    if not opt.success:
        return start
    w=np.maximum(opt.x,0);return w/w.sum()
def fit_predict(mask,group,strength):
    common=solve(mask)
    w=np.broadcast_to(common,(n,3)).copy()
    table={'global':common.tolist()}
    if group!='global':
        g=groups[group]
        for v in np.unique(g):
            sel=mask&(g==v)
            local=solve(sel,common,strength) if sel.sum()>=25 else common
            w[g==v]=local
            table[str(v)]={'n':int(sel.sum()),'weights':local.tolist()}
    ans=np.einsum('nkp,nk->np',P,w,optimize=True)
    assert np.allclose(ans.sum(axis=1),1) and np.isfinite(ans).all()
    return ans,table
def stats(p,mask):
    j=ii[mask];a=p[j];w=y[j];actual=a[np.arange(len(j)),truth[j]];t=a.argmax(axis=1)
    f=np.stack([a[:,aa==l].sum(axis=1) for l in range(6)],axis=1)
    rank=1+(a>actual[:,None]).sum(axis=1)
    return dict(n=len(j),order_logloss=float(-np.log(actual.clip(1e-15)).mean()),first_logloss=float(-np.log(f[np.arange(len(j)),w].clip(1e-15)).mean()),first_accuracy_pct=100*float((f.argmax(axis=1)==w).mean()),order_accuracy_pct=100*float((t==truth[j]).mean()),lane1_joint_pct=100*float((aa[t]==0).mean()),hits=int((t==truth[j]).sum()),mean_true_order_rank=float(rank.mean()))
specs={'global':('global',0)}
for g in ('venue','condition','venue_condition'):
    for s in (10,50,200):
        specs[f'{g}_{s}']=(g,s)
scores={'Q_frozen':{'selection':stats(q,late),'evaluation':stats(q,test)}}
# T3 uses whole-September fit so cannot enter late-September model selection.
t3=.8543478675720584*q+.14565213242794164*t1
scores['T3_frozen']={'evaluation':stats(t3,test)}
for name,(g,s) in specs.items():
    pred,_=fit_predict(early,g,s)
    scores[name]={'selection':stats(pred,late)}
selected=min(['Q_frozen']+list(specs),key=lambda k:scores[k]['selection']['order_logloss'])
tables={}
for name,(g,s) in specs.items():
    pred,tab=fit_predict(dev,g,s)
    scores[name]['evaluation']=stats(pred,test)
    tables[name]=tab
best=q if selected=='Q_frozen' else fit_predict(dev,*specs[selected])[0]
j=ii[test];delta=np.log(t3[j,truth[j]].clip(1e-15))-np.log(best[j,truth[j]].clip(1e-15))
dates=sorted(set(days[j]));blocks=np.array([[delta[days[j]==d].sum(),(days[j]==d).sum()] for d in dates]);rng=np.random.default_rng(20261208);boot=blocks[rng.integers(0,len(dates),(2000,len(dates)))].sum(axis=1)
errors=-np.log(Y[test].clip(1e-15))
out=dict(n=n,calibration_n=int(early.sum()),selection_n=int(late.sum()),selected=selected,models=scores,selected_weights=tables.get(selected,{'global':[1,0,0]}),error_correlation=np.corrcoef(errors,rowvar=False).tolist(),strata={label:{k:stats(p,test&mask) for k,p in [('Q_frozen',q),('T3_frozen',t3),('selected',best)]} for label,mask in [('lane1',y==0),('lanes2_3',(y>=1)&(y<=2)),('lanes4_6',y>=3)]},venue_results={str(v):{k:stats(p,test&(venues==v)) for k,p in [('Q_frozen',q),('T3_frozen',t3),('selected',best)]} for v in np.unique(venues[test])},paired_selected_vs_t3_logloss_delta_ci95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),limitations=['fit July-Aug, calibrate first half September, select second half, refit September; October-Dec6 repeated historical evaluation','same historical cohort, no new prospective evidence','historical exhibition timing unverified','venue/condition groups shrink toward common weights; no odds or payouts, no wagering or production changes'])
Path('conditional-mixture-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('conditional-mixture-probabilities.npz',keys=z['keys'],q3t=best.astype(np.float32))
print(json.dumps({k:v for k,v in out.items() if k not in ('venue_results','selected_weights')},ensure_ascii=False))
