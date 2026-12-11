"""Chronological X-family reference, fixed axis policy. Research only."""
import argparse,collections,gzip,itertools,json,sqlite3,unicodedata,re
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

START="2026-09-01"
END="2026-12-11"
WARMUP="2026-08-01"
ORD=np.array(list(itertools.permutations(range(1,7),3)))
SETS=np.array(list(itertools.combinations(range(1,7),3)))
INC=(SETS[:,:,None]==np.arange(1,7)).any(1).astype(float)
PRESENT=1-INC
MODELS=("G_reference","X_recent","X_opponents","X_exhibition","X_combined")
ORDERS=list(map(tuple,ORD.tolist()))
POINTS=(24,12,8)
PAIRS=list(itertools.combinations(range(1,7),2))
EVENT=np.stack([PRESENT[:,a-1]*PRESENT[:,b-1] for a,b in PAIRS],axis=1)
VARIANTS=("baseline","joint_constrained","joint_unrestricted","individual_unrestricted","skill_unrestricted","direct_pair_constrained","direct_pair_unrestricted","direct_pair_no_venue","direct_pair_shrunk")
def logits(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p))

def pair_features(z,g):
    # All source probabilities were fitted by August at latest, before evaluation.
    cols=[]
    base=np.mean([z[m].astype(float) for m in MODELS],axis=0)
    for m in MODELS:
        p=z[m].astype(float);p/=p.sum(1,keepdims=True)
        cols.append(logits(p@EVENT))
    for m in ("B_skill_course","C_exhibition","D_equipment","E_venue","F_recent_form","G_independent_positions"):
        p=g["t_"+m].astype(float);p/=p.sum(1,keepdims=True)
        present=(ORD[:,:,None]==np.arange(1,7)).any(1)
        event=np.stack([present[:,a-1]&present[:,b-1] for a,b in PAIRS],axis=1)
        cols.append(logits(p@event))
    individual=base@PRESENT
    prod=np.stack([individual[:,a-1]*individual[:,b-1] for a,b in PAIRS],axis=1)
    cols += [logits(prod),logits(base@EVENT)-logits(prod)]
    x=np.stack(cols,axis=-1)
    assert np.isfinite(x).all()
    return x

def fit_pair(x,truth,venues,prior,use_venue=True):
    ix=np.flatnonzero(prior);n=len(ix);assert n>=1000
    a=x[ix];y=truth[ix];v=venues[ix]-1
    mean=a.mean(axis=(0,1));scale=np.maximum(a.std(axis=(0,1)),.1)
    a=(a-mean)/scale;d=a.shape[2]
    from scipy.special import expit
    # Separate global pair and heavily regularized venue-pair intercepts.
    k=d+15+(360 if use_venue else 0)
    reg=np.r_[np.full(d,.006),np.full(15,.004),np.full(360,.018) if use_venue else []]
    def obj(w):
        s=a@w[:d]+w[d:d+15]
        if use_venue:s+=w[d+15:].reshape(24,15)[v]
        p=expit(s);err=(p-y)/(n*15)
        grad=np.r_[np.einsum("np,npd->d",err,a),err.sum(0)]
        if use_venue:
            u=np.zeros((24,15));np.add.at(u,v,err);grad=np.r_[grad,u.ravel()]
        return float(np.mean(np.logaddexp(0,s)-y*s)+np.dot(reg,w*w)),grad+2*reg*w
    result=minimize(obj,np.zeros(k),jac=True,method="L-BFGS-B",options={"maxiter":250,"ftol":1e-10})
    if not result.success:raise RuntimeError(str(result.message))
    return result.x,mean,scale

def pair_predict(x,venues,fit,use_venue=True):
    from scipy.special import expit
    w,mean,scale=fit;d=x.shape[2]
    s=((x-mean)/scale)@w[:d]+w[d:d+15]
    if use_venue:s+=w[d+15:].reshape(24,15)[venues-1]
    return expit(s)

def choose_axis(score,allowed=None):
    ix=[i for i,p in enumerate(PAIRS) if allowed is None or set(p).issubset(allowed)]
    return PAIRS[max(ix,key=lambda i:float(score[i]))]

def baskets(axis,p,national,local):
    # For unrestricted axes, exclude two of the other four using the unchanged
    # marginal rule. All variants retain 24/12/8 nested tickets.
    ex=sorted(set(range(1,7))-set(axis),key=lambda l:(-float(p@INC[:,l-1]),l))[:2]
    t24=[o for o in ORDERS if set(axis).issubset(o)]
    t12=[o for o in t24 if not set(ex).intersection(o)]
    t12.sort(key=lambda o:(-national[o]-2*local[o],o))
    return ex,axis,(t24,t12,t12[:8])

def compare(rows):
    return {m:metrics([r["variants"][m] for r in rows]) for m in VARIANTS}

def paired_ci(rows,name):
    by=collections.defaultdict(lambda:[0,0])
    for r in rows:
        x=by[r["day"]];x[0]+=1
        x[1]+=int(r["variants"][name]["hits"][0])-int(r["variants"]["baseline"]["hits"][0])
    a=np.array(list(by.values()),float);rng=np.random.default_rng(20261211)
    s=a[rng.integers(0,len(a),(2000,len(a)))].sum(1)
    return np.quantile(100*s[:,1]/s[:,0],[.025,.975]).tolist()


def calibration(logp,venues,truth,mask):
    ix=np.flatnonzero(mask)
    assert len(ix)>=1000
    v=venues[ix];p=logp[ix];t=truth[ix];ii=np.arange(len(ix))
    penalty=np.full((25,6),.008);penalty[0]=.002
    def obj(w):
        w=w.reshape(25,6)
        s=p+(w[0]+w[v])@INC.T
        lp=s-logsumexp(s,axis=1,keepdims=True)
        r=np.exp(lp);r[ii,t]-=1
        g=r@INC/len(ix);grad=np.zeros_like(w)
        grad[0]=g.sum(0);np.add.at(grad,v,g)
        return float(-lp[ii,t].mean()+np.sum(penalty*w*w)),(grad+2*penalty*w).ravel()
    res=minimize(obj,np.zeros(150),jac=True,method="L-BFGS-B",options={"maxiter":200})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x.reshape(25,6)

def tickets(p,national,local):
    excluded=sorted(range(1,7),key=lambda l:(-float(p@INC[:,l-1]),l))[:2]
    remaining=[l for l in range(1,7) if l not in excluded]
    pairs=[(a,b,float(p@(PRESENT[:,a-1]*PRESENT[:,b-1]))) for a,b in itertools.combinations(remaining,2)]
    pairs.sort(key=lambda x:(-x[2],x[0],x[1]))
    eligible=[x for x in pairs if x[2]>=pairs[0][2]-.02]
    def count_pair(pair):
        return sum(n for order,n in local.items() if pair[0] in order and pair[1] in order)
    axis=max(eligible,key=count_pair)[:2]
    t24=[o for o in ORDERS if set(axis).issubset(o)]
    t12=[o for o in t24 if not set(excluded).intersection(o)]
    t12.sort(key=lambda o:(-national[o]-2*local[o],o))
    assert len(t24)==24 and len(t12)==12
    return excluded,axis,(t24,t12,t12[:8])

def metrics(rows):
    n=len(rows);out={}
    for i,k in enumerate(POINTS):
        hits=sum(r["hits"][i] for r in rows);paid=sum(r["paid"][i] for r in rows);stake=n*k*100
        out[str(k)]={"n":n,"hits":hits,"hit_pct":100*hits/n if n else None,"stake":stake,"paid":paid,"profit":paid-stake,"roi":100*paid/stake if stake else None}
    return out

def main(a):
    z=np.load(a.consensus,allow_pickle=False);g=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z["keys"],g["keys"])
    keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    assert len(keys)==len(set(keys))
    days=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
    truth=ORD[g["truth3t"].astype(int)];abs_truth=np.array([tuple(sorted(set(range(1,7))-set(x))) for x in truth])
    truthset=z["truth"].astype(int)
    assert np.array_equal(abs_truth,SETS[truthset])
    # Do NOT use venue_calibrated_mean: its September fit leaks September evaluation.
    p=np.mean([z[m].astype(float) for m in MODELS],axis=0)
    assert p.shape==(len(keys),20) and np.isfinite(p).all() and (p>=0).all()
    p/=p.sum(1,keepdims=True);logp=np.log(p.clip(1e-15))
    features=pair_features(z,g);pairtruth=EVENT[truthset]
    # Explicit skill/course + recent form + independent G reference.
    skill=sum(g["t_"+m].astype(float) for m in ("B_skill_course","F_recent_form","G_independent_positions"))/3
    presence=(ORD[:,:,None]==np.arange(1,7)).any(1)
    skill_event=np.stack([presence[:,a-1]&presence[:,b-1] for a,b in PAIRS],axis=1)
    skill_pair=skill@skill_event
    direct={};direct_global={}
    wins=collections.defaultdict(set);fin=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN ? AND ? AND market IN ('3連単','３連単') AND yen>0",(WARMUP,END)):
            nums=re.findall("[1-6]",unicodedata.normalize("NFKC",c))
            if len(nums)==len(set(nums))==3:wins[d,int(v),int(r)].add((tuple(map(int,nums)),int(y)))
        for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN ? AND ?",(WARMUP,END)):
            try:fin[d,int(v),int(r)].add((int(l),int(f)))
            except (ValueError,TypeError):pass
        target_n=db.execute("SELECT COUNT(*) FROM (SELECT DISTINCT day,venue,race FROM entries WHERE day BETWEEN ? AND ?)",(START,END)).fetchone()[0]
    settled={}
    for k,w in wins.items():
        fs=fin[k]
        if len(w)==1 and len(fs)==6 and {x[0] for x in fs}=={1,2,3,4,5,6} and {x[1] for x in fs}=={1,2,3,4,5,6}:
            o,y=next(iter(w))
            if o==tuple(l for l,f in sorted(fs,key=lambda x:x[1])[:3]):settled[k]=(o,y)
    target=[i for i,k in enumerate(keys) if START<=k[0]<=END]
    assert target
    periods=[];q={}
    for m in sorted(set(days[i][:7] for i in target)):
        ix=np.array([i for i in target if days[i].startswith(m)])
        # Components fitted July-August; month-specific offsets use dates strictly earlier than test month.
        prior=(days>=WARMUP)&(days<m+"-01")
        assert max(days[prior])<min(days[ix])
        w=calibration(logp,venues,truthset,prior)
        s=logp[ix]+(w[0]+w[venues[ix]])@INC.T
        prob=np.exp(s-logsumexp(s,axis=1,keepdims=True))
        q.update(zip(ix,prob))
        trained=fit_pair(features,pairtruth,venues,prior,True)
        global_fit=fit_pair(features,pairtruth,venues,prior,False)
        direct.update(zip(ix,pair_predict(features[ix],venues[ix],trained,True)))
        direct_global.update(zip(ix,pair_predict(features[ix],venues[ix],global_fit,False)))
        periods.append({"month":m,"calibration_n":int(prior.sum()),"calibration_through":str(max(days[prior])),"archive_target_n":len(ix)})
    history=sorted(settled.items());h=0;national=collections.Counter();local=collections.defaultdict(collections.Counter);rows=[];missing=[]
    for i in sorted(target,key=lambda i:keys[i]):
        k=keys[i];d,v,r=k
        while h<len(history) and history[h][0][0]<d:
            hk,(o,y)=history[h];national[o]+=1;local[hk[1]][o]+=1;h+=1
        if k not in settled or settled[k][0]!=tuple(truth[i]):
            missing.append([*k,"normal unique result or truth mismatch"]);continue
        assert national
        ex,axis,ts=tickets(q[i],national,local[v]);o,y=settled[k]
        allowed=set(range(1,7))-set(ex)
        joint=q[i]@EVENT
        ind=q[i]@PRESENT
        prod=np.array([ind[a-1]*ind[b-1] for a,b in PAIRS])
        candidates={"joint_constrained":choose_axis(joint,allowed),
            "joint_unrestricted":choose_axis(joint),
            "individual_unrestricted":choose_axis(prod),
            "skill_unrestricted":choose_axis(skill_pair[i]),
            "direct_pair_constrained":choose_axis(direct[i],allowed),
            "direct_pair_unrestricted":choose_axis(direct[i]),
            "direct_pair_no_venue":choose_axis(direct_global[i]),
            "direct_pair_shrunk":choose_axis(.5*direct[i]+.5*joint)}
        variants={"baseline":(ex,axis,ts)}
        variants.update({m:baskets(ax,q[i],national,local[v]) for m,ax in candidates.items()})
        out={}
        for name,(e,ax,t) in variants.items():
            assert tuple(map(len,t))==POINTS and not set(e).intersection(ax)
            hits=[o in u for u in t]
            assert hits[0]==set(ax).issubset(o)
            out[name]={"axis":ax,"excluded":e,"hits":hits,"paid":[y if x else 0 for x in hits]}
        rows.append({"day":d,"venue":v,"race":r,"actual":o,"variants":out,"history_n":sum(national.values())})
    overall=compare(rows)
    assert len(rows)==13500 and overall["baseline"]["24"]["hits"]==7641 and overall["baseline"]["24"]["paid"]==22996860
    assert overall["baseline"]["12"]["hits"]==5643 and overall["baseline"]["8"]["hits"]==5007
    dev=[r for r in rows if r["day"]<"2026-11-01"];hold=[r for r in rows if r["day"]>="2026-11-01"]
    ds=compare(dev);hs=compare(hold)
    selected=max(VARIANTS,key=lambda m:(ds[m]["24"]["hit_pct"],m=="baseline"))
    report={"research_only":True,"retrospective":True,"objective":"Both selected axis boats finish in top three; independent of order and payout","requested":[START,END],"actual_range":[rows[0]["day"],rows[-1]["day"]],"db_entry_target_n":target_n,"archive_target_n":len(target),"scored_n":len(rows),"periods":periods,"all":overall,"monthly":{m:compare([r for r in rows if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rows})},"venue":{str(v):compare([r for r in rows if r["venue"]==v]) for v in range(1,25)},"development":ds,"holdout":hs,"development_selected":selected,"holdout_axis_delta_pp":hs[selected]["24"]["hit_pct"]-hs["baseline"]["24"]["hit_pct"],"holdout_axis_ci":{m:paired_ci(hold,m) for m in VARIANTS if m!="baseline"},"unresolved":missing,"limitations":["Same 13500 normal verified settlement cohort; no race filtering by score or outcome. Direct pair labels derived from confirmed top-three set. Monthly models use earlier dates only.","X-family historical reference, not December frozen X20. Skill, course, recent form and opponent features reused from existing frozen components; no fresh raw feature extraction.","Development September-October, evaluation November-December 5; historical cohort previously examined, not genuinely prospective. No automatic production promotion.","No odds, refunds or real wagers; historical exhibition timestamps not individually verified."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,separators=(",",":"))
    print(json.dumps({k:v for k,v in report.items() if k not in ("venue","unresolved","monthly","development","holdout")},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
