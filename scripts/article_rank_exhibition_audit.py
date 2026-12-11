"""Article-inspired historical rank probability research, not a wagering system."""
import argparse,collections,itertools,json,sqlite3
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,hstack
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import OneHotEncoder

LANES=set(range(1,7))
ORD=np.array(list(itertools.permutations(range(6),3)))
PRESENT=(ORD[:,:,None]==np.arange(6)).any(1).astype(float)
def num(x):
    try:
        x=float(x);return x if np.isfinite(x) else None
    except (ValueError,TypeError):return None
def read_data(db,ex):
    E=collections.defaultdict(dict);F=collections.defaultdict(dict);X=collections.defaultdict(dict);bad=set();bx=set()
    def put(rows,invalid,k,l,v):
        if l in rows[k] and rows[k][l]!=v:invalid.add(k)
        rows[k][l]=v
    with sqlite3.connect(f"file:{db}?mode=ro",uri=True) as c:
        cols={r[1] for r in c.execute("PRAGMA table_info(entries)")}
        motorcol=next((k for k in ("motor_number","motor_no","motor") if k in cols),None)
        msql='"'+motorcol+'"' if motorcol else 'NULL'
        for d,v,r,l,reg,n,local,m,bt,mid in c.execute(f"SELECT DISTINCT day,venue,race,lane,registration,national,local,motor_rate,boat_rate,{msql} FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:
                n,local,m,bt=map(num,(n,local,m,bt))
                if n is None or m is None:continue
                put(E,bad,(d,int(v),int(r)),int(l),(int(reg),n,local if local is not None else n,m,bt if bt is not None else 35.,str(mid) if mid is not None else None))
            except (ValueError,TypeError):pass
        for d,v,r,l,reg,f in c.execute("SELECT DISTINCT day,venue,race,lane,registration,finish FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:put(F,bad,(d,int(v),int(r)),int(l),(int(reg),int(f)))
            except (ValueError,TypeError):pass
    with sqlite3.connect(f"file:{ex}?mode=ro",uri=True) as c:
        cols={r[1] for r in c.execute("PRAGMA table_info(exhibition)")}
        if not {"day","venue","race","lane","registration","exhibition_time"}<=cols:raise ValueError("saved exhibition schema unavailable")
        for d,v,r,l,reg,t in c.execute("SELECT DISTINCT day,venue,race,lane,registration,exhibition_time FROM exhibition WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:
                t=float(t)
                if 5<t<9:put(X,bx,(d,int(v),int(r)),int(l),(int(reg),t))
            except (ValueError,TypeError):pass
    keys=[];entries=[];times=[];ys=[];coverage=collections.Counter();daily=collections.defaultdict(collections.Counter)
    for k,e in sorted(E.items()):
        d,v,r=k;daily[d]["entry_races"]+=1
        f=F[k]
        if k in bad or set(e)!=LANES or set(f)!=LANES or len({x[0] for x in e.values()})!=6 or {a[1] for a in f.values()}!=LANES or any(e[l][0]!=f[l][0] for l in LANES):
            coverage["ineligible_identity_or_result"]+=1;continue
        daily[d]["normal_races"]+=1
        x=X[k]
        if k in bx or set(x)!=LANES or any(x[l][0]!=e[l][0] for l in LANES):
            coverage["missing_or_conflicting_exhibition"]+=1;continue
        daily[d]["complete_races"]+=1
        keys.append(k);entries.append([e[l] for l in range(1,7)]);times.append([x[l][1] for l in range(1,7)])
        ys.append([l-1 for l,_ in sorted(f.items(),key=lambda z:z[1][1])[:3]])
    return keys,entries,np.array(times),np.array(ys),dict(coverage),daily,motorcol
def softmax(a):return np.exp(a-logsumexp(a,axis=-1,keepdims=True))
def fit(A,y,train,pen):
    ids=np.flatnonzero(train);i=np.arange(len(ids));yy=y[ids]
    rows=(ids[:,None]*6+np.arange(6)).ravel();x=A[rows];n=len(ids)
    # Shared latent strength, Plackett-Luce likelihood for observed top three.
    # Ridge penalties are fixed, analogous to zero-centered Gaussian priors (MAP, not MCMC).
    masks=[]
    for j in range(3):
        ok=np.ones((n,6),bool)
        for t in range(j):ok[i,yy[:,t]]=False
        masks.append(ok)
    def obj(w):
        z=(x@w).reshape(n,6);err=np.zeros_like(z);loss=0.
        for j,ok in enumerate(masks):
            a=np.where(ok,z,-np.inf);lz=logsumexp(a,axis=1)
            loss+=float(np.mean(lz-z[i,yy[:,j]]))/3
            q=np.exp(a-lz[:,None]);q[i,yy[:,j]]-=1;err+=q/(3*n)
        return loss+float(np.dot(pen,w*w)),np.asarray(x.T@err.ravel()).ravel()+2*pen*w
    result=minimize(obj,np.zeros(A.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":300,"ftol":1e-8,"gtol":1e-6})
    if not result.success:raise RuntimeError(str(result.message))
    return result.x
def probability(z):
    e=np.exp(z-z.max(1,keepdims=True));a,b,c=ORD.T;s=e.sum(1)[:,None]
    p=e[:,a]/s*e[:,b]/(s-e[:,a])*e[:,c]/(s-e[:,a]-e[:,b])
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    return p
def metrics(p,y,mask):
    p=p[mask];y=y[mask];n=len(y)
    if not n:return {"n":0}
    i=np.arange(n);first=p@((ORD[:,0,None]==np.arange(6)).astype(float));top=p@PRESENT
    truth=np.zeros((n,6));truth[i[:,None],y]=1
    actual=np.argmax((ORD[None,:,:]==y[:,None,:]).all(2),axis=1)
    best=first.argmax(1)
    return {"n":n,"first_accuracy":100*float(np.mean(best==y[:,0])),"first_log_loss":float(-np.mean(np.log(first[i,y[:,0]].clip(1e-15)))),"order_log_loss":float(-np.mean(np.log(p[i,actual].clip(1e-15)))),"top3_brier":float(np.mean((top-truth)**2)),"first_mean_confidence":100*float(np.mean(first[i,best]))}
def main(a):
    keys,e,times,y,coverage,daily,motorcol=read_data(a.db,a.exhibition)
    d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys]);n=len(keys)
    train=d<"2026-09-01";test=~train;assert train.sum()>=1000 and test.sum()>=1000,(int(train.sum()),int(test.sum()),coverage)
    lane=np.tile(np.arange(1,7),(n,1));venue=np.broadcast_to(v[:,None],lane.shape)
    reg=np.array([[b[0] for b in x] for x in e]);rates=np.asarray([[[b[1],b[2],b[3],b[4]] for b in x] for x in e])
    speed=(times.mean(1,keepdims=True)-times)/.1
    gap=np.round(times-times.min(1,keepdims=True),2)
    rank=(times[:,:,None]>times[:,None,:]).sum(2)/5
    def cat(values,penalty):
        raw=np.asarray(values).reshape(n*6,1).astype(str)
        enc=OneHotEncoder(handle_unknown="ignore",sparse_output=True)
        enc.fit(raw[np.repeat(train,6)])
        mat=enc.transform(raw).tocsr()
        return mat,np.full(mat.shape[1],penalty),enc.categories_[0]
    def dense(x,penalty):
        z=np.asarray(x).reshape(n*6,-1);return csr_matrix(z),np.full(z.shape[1],penalty),None
    L=cat(lane,.002);V=cat(venue*10+lane,.015);R=cat(reg,.00005);RL=cat(reg*10+lane,.0002)
    skill=dense(np.stack([(rates[:,:,0]-5)/2,(rates[:,:,1]-rates[:,:,0])/2],axis=-1),.005)
    equipment=dense((rates[:,:,2:]-35)/20,.005)
    timing=dense(np.stack([speed,rank],axis=-1),.005)
    # Lane/venue timing residual means fit on training dates alone.
    residual=speed.copy();means={}
    for vv in range(1,25):
        for l in range(1,7):
            z=train&(v==vv);n0=int(z.sum())
            local=float(speed[z,l-1].sum()/(n0+100))
            residual[v==vv,l-1]-=local
            means[f"{vv:02d}-{l}"]=local
    adjust=dense(np.stack([residual,rank,speed*(lane!=1),gap>=.15],axis=-1),.005)
    interaction=dense(np.stack([residual*(rates[:,:,2]-35)/20,residual*(rates[:,:,0]-5)/2],axis=-1),.01)
    variants={"lane":[L],"lane_venue":[L,V],"lane_rider":[L,V,skill,R],"rider_lane":[L,V,skill,R,RL],"motor_rate":[L,V,skill,R,RL,equipment],"exhibition_raw":[L,V,skill,R,RL,equipment,timing],"exhibition_adjusted":[L,V,skill,R,RL,equipment,adjust],"exhibition_interaction":[L,V,skill,R,RL,equipment,adjust,interaction]}
    truth=np.zeros((n,6),bool);truth[np.arange(n)[:,None],y]=True
    results={};effects={}
    for name,blocks in variants.items():
        A=hstack([b[0] for b in blocks],format="csr");pen=np.concatenate([b[1] for b in blocks]);w=fit(A,y,train,pen)
        z=(A@w).reshape(n,6);p=probability(z)
        results[name]={"all":metrics(p,y,test),"monthly":{m:metrics(p,y,test&np.char.startswith(d,m)) for m in sorted(set(x[:7] for x in d[test]))},"venue":{str(k):metrics(p,y,test&(v==k)) for k in range(1,25)}}
        effects[name]={"lane":{str(k):float(a) for k,a in zip(L[2],w[:L[0].shape[1]])},"coefficient_sd_by_block":[]}
        j=0
        for b in blocks:
            a0=w[j:j+b[0].shape[1]];effects[name]["coefficient_sd_by_block"].append(float(a0.std()));j+=len(a0)
    def bands(mask):
        out={}
        for lo,hi in ((0,.05),(.05,.10),(.10,.15),(.15,.20),(.20,1e9)):
            z=mask&(gap>=lo)&(gap<hi);nn=int(z.sum())
            out[f"{lo:.2f}-{hi if hi<10 else 'plus'}"]={"boats":nn,"top3_pct":100*float(truth[z].mean()) if nn else None,"first_pct":100*float((lane-1==y[:,0,None])[z].mean()) if nn else None}
        return out
    base=np.broadcast_to(test[:,None],lane.shape)
    report={"research_only":True,"article_sources":["https://static.chunichi.co.jp/chuspo/pages/feature/kyotei/betting_against_the_odds_in_boat_races.html","https://fukuoka-kyotei.com/beginner/exhibition_time/"],"cohort":n,"training_n":int(train.sum()),"evaluation_n":int(test.sum()),"training_end":"2026-08-31","evaluation_period":["2026-09-01","2026-12-05"],"coverage":coverage,"monthly_coverage":{},"model_metrics":results,"coefficient_diagnostics":effects,"exhibition_gap":{"all":bands(base),"lane":{str(l):bands(base&(lane==l)) for l in range(1,7)},"venue":{str(k):bands(base&(venue==k)) for k in range(1,25)}},"motor_id_column":motorcol,"limitations":["MAP-style regularized Plackett-Luce model with shared latent strength, not the article's Gaussian rank simulation or full Bayesian posterior. Coefficients are associations, not causal effects. Motor rate is a proxy; no motor-ID effect fitted because reset/cycle identity is unverified. No direct straight/turn-lap time or weather effects unless separately authenticated. No payout analysis, actual wagers or production changes. Historical exhibition timestamps not individually verified. Evaluation months previously examined, not prospective."]}
    for day,counts in daily.items():
        m=report["monthly_coverage"].setdefault(day[:7],{})
        for k,vv in counts.items():m[k]=m.get(k,0)+vv
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"cohort":n,"training_n":int(train.sum()),"evaluation_n":int(test.sum()),"metrics":{k:v["all"] for k,v in results.items()},"exhibition_gap":report["exhibition_gap"]["all"]},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("db","exhibition","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
