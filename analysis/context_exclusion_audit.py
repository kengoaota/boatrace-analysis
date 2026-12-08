"""Research-only exclusion likelihood: chronological history, opponents, exhibition."""
import sys,json,sqlite3
from pathlib import Path
from collections import defaultdict,deque
from itertools import combinations
from datetime import date
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from annual_order_audit import ORD
dbpath,expath,prob=sys.argv[1:]
z=np.load(prob,allow_pickle=False)
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
N=len(keys);assert N==len(set(keys))==24078
days=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
train=days<'2026-09-01';dev=(days>='2026-09-01')&(days<'2026-10-01');test=days>='2026-10-01'
assert (train.sum(),dev.sum(),test.sum())==(9730,4553,9795)
actual=np.asarray(ORD)[z['truth3t'].astype(int)]
absent=~(actual[:,:,None]==np.arange(6)).any(1)
sets=np.array(list(combinations(range(6),3)));inc=(sets[:,:,None]==np.arange(6)).any(1).astype(float)
truth=absent[:,sets].all(2).argmax(1)
ord_abs=~(np.asarray(ORD)[:,:,None]==np.arange(6)).any(1)
mapping=ord_abs[:,sets].all(2).astype(float)
q=z['t_G_independent_positions'].astype(float)@mapping;q/=q.sum(1,keepdims=True)
lanes=set(range(1,7))
entries=defaultdict(dict);fin=defaultdict(dict);ex=defaultdict(dict)
bad=set();badf=set();bade=set()
def put(rows,bad,k,l,v):
    if l in rows[k] and rows[k][l]!=v:bad.add(k)
    rows[k][l]=v
def num(v):
    try:
        v=float(v);return v if np.isfinite(v) else None
    except (TypeError,ValueError):return None
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for d,v,r,l,reg in db.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        put(entries,bad,(d,v,r),l,reg)
    for d,v,r,l,reg,f,st in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,start FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        try:f=int(f)
        except (TypeError,ValueError):continue
        if f in lanes:put(fin,badf,(d,v,r),l,(reg,f,num(st)))
with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
    for d,v,r,l,reg,t,st in db.execute("SELECT day,venue,race,lane,registration,exhibition_time,exhibition_st FROM exhibition"):
        t=num(t)
        if t is not None and 5<t<9:put(ex,bade,(d,v,r),l,(reg,t,num(st)))
def valid(k):
    a=entries.get(k,{})
    return k not in bad and set(a)==lanes and all(a.values()) and len(set(a.values()))==6
byday=defaultdict(list);requests=defaultdict(list)
for k,a in fin.items():
    if valid(k) and k not in badf and set(a)==lanes and {v[1] for v in a.values()}==lanes and all(a[l][0]==entries[k][l] for l in lanes):byday[k[0]].append(k)
for i,k in enumerate(keys):requests[k[0]].append(i)
H=defaultdict(deque);P=defaultdict(deque)
R=np.zeros((N,6,15));O=np.zeros((N,6,8));E=np.zeros((N,6,9))
identity=np.zeros(N,bool);exok=np.zeros(N,bool);pairok=np.zeros((N,6),bool)
def trim(h,t,w):
    while h and h[0][0]<t-w:h.popleft()
    return list(h)
def avg(a,fn,prior):return sum(fn(x) for x in a)/(len(a)+prior)
for d in sorted(set(byday)|set(requests)):
    t=date.fromisoformat(d).toordinal()
    for i in requests[d]:
        k=keys[i]
        if not valid(k):continue
        identity[i]=True;a=entries[k]
        for l in range(1,7):
            reg=a[l];h=trim(H[reg],t,90);v=[]
            for w in (14,30,90):
                s=[x for x in h if x[0]>=t-w];sl=[x for x in s if x[1]==l];ss=[x for x in s if x[3] is not None and 0<=x[3]<=.5]
                v += [np.log1p(len(s))/5,avg(s,lambda x:float(x[2]>3)-.5,12),avg(sl,lambda x:float(x[2]>3)-.5,8),avg(ss,lambda x:(x[3]-.17)*10,12),avg(s,lambda x:(x[2]-3.5)/3,12)]
            R[i,l-1]=v
            p=[];cnt=[];joint=[]
            for j in range(1,7):
                if j==l:continue
                ph=trim(P[reg,a[j]],t,180)
                p.append(avg(ph,lambda x:x[1],6));cnt.append(np.log1p(len(ph))/4)
                joint.append(avg(ph,lambda x:x[2],6))
            pairok[i,l-1]=any(cnt)
            O[i,l-1]=[np.mean(p),min(p),max(p),np.mean(cnt),max(cnt),np.mean(joint),min(joint),max(joint)]
        b=ex.get(k,{})
        if k not in bade and set(b)==lanes and all(b[l][0]==a[l] for l in lanes):
            exok[i]=True
            et=np.array([b[l][1] for l in range(1,7)])
            st=np.array([b[l][2] if b[l][2] is not None else np.nan for l in range(1,7)])
            ok=np.isfinite(st)&(st>=0)&(st<=.5)
            for l in range(6):
                E[i,l]=[(et[l]-et.mean())/.1,(et[l]-et.min())/.1,(et<et[l]).sum()/5,(st[l]-.17)*10 if ok[l] else 0,float(ok[l]),float(np.isfinite(st[l]) and st[l]<0),1,(et[l]-et[l-1])/.1 if l else 0,(et[l]-et[l+1])/.1 if l<5 else 0]
    # Strict date boundary: update only after every feature for this date was built.
    for k in byday[d]:
        a=fin[k]
        for l,(reg,f,st) in a.items():
            H[reg].append((t,l,f,st))
            for j,(other,fo,_) in a.items():
                if l!=j:P[reg,other].append((t,float(f>fo)-.5,float(f>3 and fo>3)-.2))
assert identity.mean()>.95 and exok.mean()>.90
def rel(a):return np.concatenate([a,a-a.mean(1,keepdims=True)],axis=2)
# Candidate-set score; fit only Jul-Aug, select by Sep probability loss, test Oct-Dec.
def fit(f):
    f=rel(f);scale=np.maximum(np.sqrt(np.mean(f[train]**2,axis=(0,1))),.05)
    f=np.clip(f/scale,-8,8);a=f[train];tt=truth[train];prior=np.log(q[train].clip(1e-15))
    def obj(w):
        s=prior+(a@w)@inc.T;lp=s-logsumexp(s,axis=1,keepdims=True);p=np.exp(lp)
        p[np.arange(len(tt)),tt]-=1
        return float(-lp[np.arange(len(tt)),tt].mean()+.01*np.dot(w,w)),np.einsum('nl,nld->d',p@inc,a,optimize=True)/len(tt)+.02*w
    r=minimize(obj,np.zeros(f.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':200})
    if not r.success:raise RuntimeError(str(r.message))
    s=np.log(q.clip(1e-15))+(f@r.x)@inc.T
    return np.exp(s-logsumexp(s,axis=1,keepdims=True))
models={'G_reference':q,'X_recent':fit(R),'X_opponents':fit(O),'X_exhibition':fit(E),'X_combined':fit(np.concatenate([R,O,E],axis=2))}
comb={k:np.array(list(combinations(range(6),k))) for k in (1,2,3)}
events={k:(inc[:,v].sum(2)==k).astype(float) for k,v in comb.items()}
truth_events={k:absent[:,v].all(2) for k,v in comb.items()}
def metrics(p,mask):
    a={'n':int(mask.sum()),'joint_logloss':float(-np.log(p[np.arange(N),truth][mask].clip(1e-15)).mean())}
    for k,v in events.items():
        pr=p@v;pick=pr.argmax(1);conf=pr[np.arange(N),pick][mask];hit=truth_events[k][np.arange(N),pick][mask]
        bins=[]
        for lo,hi in [(0,.6),(.6,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.000001)]:
            b=(conf>=lo)&(conf<hi)
            if b.any():bins.append({'lo':lo,'hi':min(hi,1),'n':int(b.sum()),'success':int(hit[b].sum()),'success_pct':float(100*hit[b].mean()),'mean_confidence_pct':float(100*conf[b].mean())})
        a[str(k)]={'success':int(hit.sum()),'success_pct':float(100*hit.mean()),'brier':float(np.mean((conf-hit)**2)),'confidence_bins':bins}
    return a
out={'research_only':True,'virtual_only':True,'production_eligible':False,'train_n':int(train.sum()),'selection_n':int(dev.sum()),'test_n':int(test.sum()),'coverage':{'identity':int(identity.sum()),'exhibition':int(exok.sum()),'opponent_boat_rows':int(pairok.sum())},'limitations':['Existing frozen G model fitted Jan-Jun; incremental models fitted Jul-Aug only','Sep used for model selection; Oct-Dec historical holdout has been studied previously, not new prospective evidence','Historical exhibition publication timestamp not established individually','Missing features retained with neutral values and flags; opponent counts shrink sparse records','No payouts, betting recommendations or production changes'],'models':{}}
for m,p in models.items():
    out['models'][m]={'selection':metrics(p,dev),'test':metrics(p,test),'monthly':{d:metrics(p,test&np.char.startswith(days,d)) for d in ('2026-10','2026-11','2026-12')},'venue':{str(v):metrics(p,test&(venues==v)) for v in sorted(set(venues[test]))}}
out['selected_by_september_logloss']=min(models,key=lambda m:out['models'][m]['selection']['joint_logloss'])
Path('context-exclusion-report.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
summary={**out,'models':{m:{k:v[k] for k in ('selection','test')} for m,v in out['models'].items()}}
Path('context-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({'selected':out['selected_by_september_logloss'],'test_n':out['test_n'],'coverage':out['coverage'],'results':{m:{k:v['test'][k]['success_pct'] for k in ('1','2','3')} for m,v in out['models'].items()}}))
