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
VARIANTS=("baseline","joint_exclusion","skill_form","position_calibrated","learned_ensemble","combined","combined_frequency")
ORDER_MODELS=("B_skill_course","C_exhibition","D_equipment","E_venue","F_recent_form","G_independent_positions")

ORDER_INDEX={o:i for i,o in enumerate(ORDERS)}
GROUP=np.array([list(map(tuple,SETS.tolist())).index(tuple(sorted(set(range(1,7))-set(o)))) for o in ORDERS])
CANDIDATES=[]
for ex in itertools.combinations(range(1,7),2):
    for ax in itertools.combinations([l for l in range(1,7) if l not in ex],2):
        a=[i for i,o in enumerate(ORDERS) if set(ax).issubset(o)]
        b=[i for i in a if not set(ex).intersection(ORDERS[i])]
        CANDIDATES.append((ex,ax,a,b))
C24=np.array([c[2] for c in CANDIDATES]);C12=np.array([c[3] for c in CANDIDATES])
assert C24.shape==(90,24) and C12.shape==(90,12)

def mixture_weights(components,truth,prior):
    # Regularized likelihood, never fit on the evaluation month.
    ix=np.flatnonzero(prior)
    chosen=np.stack([a[ix,truth[ix]] for a in components],axis=1).astype(float)
    chosen=np.maximum(chosen,1e-15)
    n=len(components);uniform=np.full(n,1/n)
    def loss(w):
        p=chosen@w
        return -np.log(p).mean()+.02*np.sum((w-uniform)**2), -(chosen/p[:,None]).mean(0)+.04*(w-uniform)
    res=minimize(loss,uniform,jac=True,method="SLSQP",bounds=[(.01,1)]*n,
                 constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones(n)}],
                 options={"maxiter":200,"ftol":1e-10})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x

def order_calibration(q,venues,truth,prior):
    # Conditional rank calibration within each three-boat set; separate
    # first/second/third lane offsets, with strongly shrunk venue offsets.
    ix=np.flatnonzero(prior);v=venues[ix];t=truth[ix]
    group=GROUP[t]
    ordered_groups=np.stack([np.flatnonzero(GROUP==j) for j in range(20)])
    choice=ordered_groups[group];y=(choice==t[:,None]).argmax(1)
    f=np.eye(6)[ORD-1].reshape(120,18)
    features=f[choice];lp=np.log(np.maximum(q[ix[:,None],choice],1e-15))
    ii=np.arange(len(ix));reg=np.full((25,18),.02);reg[0]=.005
    def obj(w):
        w=w.reshape(25,18);s=lp+np.einsum("nkd,nd->nk",features,w[0]+w[v])
        a=s-logsumexp(s,axis=1,keepdims=True);p=np.exp(a);p[ii,y]-=1
        b=np.einsum("nk,nkd->nd",p,features)/len(ix);grad=np.zeros_like(w)
        grad[0]=b.sum(0);np.add.at(grad,v,b)
        return float(-a[ii,y].mean()+np.sum(reg*w*w)),(grad+2*reg*w).ravel()
    res=minimize(obj,np.zeros(25*18),jac=True,method="L-BFGS-B",options={"maxiter":200})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x.reshape(25,18)

def conditioned(q,venues,w):
    f=np.eye(6)[ORD-1].reshape(120,18)
    score=np.log(np.maximum(q,1e-15))+(w[0]+w[venues])@f.T
    for j in range(20):
        ix=GROUP==j;score[:,ix]-=logsumexp(score[:,ix],axis=1,keepdims=True)
    return np.exp(score)

def joint_basket(p,ordered,national,local,frequency=False):
    # Pick the pair with highest JOINT absence probability, not the two
    # highest marginal absence probabilities; then optimize pair presence.
    ex=max(itertools.combinations(range(1,7),2),key=lambda e:float(p@(INC[:,e[0]-1]*INC[:,e[1]-1])))
    options=[j for j,c in enumerate(CANDIDATES) if c[0]==ex]
    vals=ordered[C12[options]].sum(1)
    j=options[int(vals.argmax())];e,a,c,d=CANDIDATES[j]
    t24=[ORDERS[k] for k in c];t12=[ORDERS[k] for k in d]
    if frequency:
        t12.sort(key=lambda o:(-national[o]-2*local[o],o))
    else:
        t12.sort(key=lambda o:(-ordered[ORDER_INDEX[o]],o))
    return e,a,(t24,t12,t12[:8])

def alternatives(p,ordered,national,local,extra):
    ex,ax,ts=tickets(p,national,local)
    out={"baseline":(ex,ax,ts)}
    out["joint_exclusion"]=joint_basket(p,ordered,national,local,True)
    for name in ("skill_form","position_calibrated","learned_ensemble","combined","combined_frequency"):
        marginal,order=extra[name]
        if name=="combined" or name=="combined_frequency":
            out[name]=joint_basket(marginal,order,national,local,name=="combined_frequency")
        else:
            e,a,t=tickets(marginal,national,local)
            rank=sorted(t[1],key=lambda o:(-order[ORDER_INDEX[o]],o))
            out[name]=(e,a,(t[0],rank,rank[:8]))
    return out

def compare(rows):
    return {m:metrics([dict(hits=r["variants"][m]["hits"],paid=r["variants"][m]["paid"]) for r in rows]) for m in VARIANTS}

def boot(rows,name):
    # Paired day blocks: descriptive uncertainty, not prospective proof.
    groups=collections.defaultdict(lambda:[0,0,0])
    for r in rows:
        a=r["variants"][name];b=r["variants"]["baseline"];g=groups[r["day"]]
        g[0]+=1;g[1]+=int(a["hits"][2])-int(b["hits"][2]);g[2]+=a["paid"][2]-b["paid"][2]
    x=np.array(list(groups.values()),float)
    if not len(x):return None
    rng=np.random.default_rng(20261211)
    y=x[rng.integers(0,len(x),size=(2000,len(x)))].sum(1)
    return {"hit_delta_pp_ci95":np.quantile(100*y[:,1]/y[:,0],[.025,.975]).tolist(),"roi_delta_pp_ci95":np.quantile(100*y[:,2]/(800*y[:,0]),[.025,.975]).tolist()}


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
    g_order=g["t_G_independent_positions"].astype(float)
    assert g_order.shape==(len(keys),120) and np.isfinite(g_order).all() and (g_order>=0).all()
    g_order=np.maximum(g_order,1e-15);g_order/=g_order.sum(1,keepdims=True)
    group_mass=np.stack([g_order[:,GROUP==j].sum(1) for j in range(20)],axis=1)
    conditional=g_order/group_mass[:,GROUP]
    base_components=[z[m].astype(float) for m in MODELS]
    order_components=[g["t_"+m].astype(float) for m in ORDER_MODELS]
    for a0 in order_components:
        assert a0.shape==g_order.shape and np.isfinite(a0).all() and (a0>=0).all()
        a0[:]=np.maximum(a0,1e-15);a0/=a0.sum(1,keepdims=True)
    skill=(order_components[0]+order_components[4]+g_order)/3
    truth_order=g["truth3t"].astype(int)
    extras={}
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
        # Fit prior-month component weights, and calibrate conditional positions
        # independently of the unordered prediction.
        uw=mixture_weights(base_components,truthset,prior)
        ow=mixture_weights(order_components,truth_order,prior)
        mfull=sum(weight*comp for weight,comp in zip(uw,base_components))
        mlog=np.log(np.maximum(mfull,1e-15))
        mw=calibration(mlog,venues,truthset,prior)
        ms=mlog[ix]+(mw[0]+mw[venues[ix]])@INC.T
        mp=np.exp(ms-logsumexp(ms,axis=1,keepdims=True))
        ofull=sum(weight*comp for weight,comp in zip(ow,order_components))
        posw=order_calibration(g_order,venues,truth_order,prior)
        mixw=order_calibration(ofull,venues,truth_order,prior)
        sc=conditioned(skill[ix],venues[ix],np.zeros((25,18)))
        pc=conditioned(g_order[ix],venues[ix],posw)
        mc=conditioned(ofull[ix],venues[ix],mixw)
        for j,k0 in enumerate(ix):
            extras[int(k0)]={"skill_form":(prob[j],prob[j][GROUP]*sc[j]),
                "position_calibrated":(prob[j],prob[j][GROUP]*pc[j]),
                "learned_ensemble":(mp[j],mp[j][GROUP]*mc[j]),
                "combined":(mp[j],mp[j][GROUP]*mc[j]),
                "combined_frequency":(mp[j],mp[j][GROUP]*mc[j])}
        periods.append({"month":m,"calibration_n":int(prior.sum()),"calibration_through":str(max(days[prior])),"archive_target_n":len(ix)})
    history=sorted(settled.items());h=0;national=collections.Counter();local=collections.defaultdict(collections.Counter);rows=[];missing=[]
    for i in sorted(target,key=lambda i:keys[i]):
        k=keys[i];d,v,r=k
        while h<len(history) and history[h][0][0]<d:
            hk,(o,y)=history[h];national[o]+=1;local[hk[1]][o]+=1;h+=1
        if k not in settled or settled[k][0]!=tuple(truth[i]):
            missing.append([*k,"normal unique result or truth mismatch"]);continue
        assert national
        ordered=q[i][GROUP]*conditional[i];assert np.isclose(ordered.sum(),1)
        o,y=settled[k];vs={}
        for name,(ex,axis,ts) in alternatives(q[i],ordered,national,local[v],extras[i]).items():
            assert tuple(map(len,ts))==POINTS
            assert len(set(ts[2]))==8 and set(ts[2]).issubset(ts[1]) and set(ts[1]).issubset(ts[0])
            hits=[o in t for t in ts]
            vs[name]={"axis":axis,"excluded":ex,"tickets8":ts[2],"hits":hits,"paid":[y if x else 0 for x in hits]}
        rows.append({"day":d,"venue":v,"race":r,"actual":o,"variants":vs,"history_n":sum(national.values())})
    overall=compare(rows)
    # Baseline parity: the previous report is the immutable reference.
    assert len(rows)==13500 and overall["baseline"]["8"]["hits"]==5007 and overall["baseline"]["8"]["paid"]==8487330
    assert overall["baseline"]["12"]["hits"]==5643 and overall["baseline"]["12"]["paid"]==12050300
    assert overall["baseline"]["24"]["hits"]==7641 and overall["baseline"]["24"]["paid"]==22996860
    development=[r for r in rows if r["day"]<"2026-11-01"]
    holdout=[r for r in rows if r["day"]>="2026-11-01"]
    dev=compare(development);hold=compare(holdout)
    def better(stats,m):
        return stats[m]["8"]["hit_pct"]>stats["baseline"]["8"]["hit_pct"] and stats[m]["8"]["roi"]>stats["baseline"]["8"]["roi"]
    eligible=[m for m in VARIANTS if m!="baseline" and better(dev,m)]
    selection=max(eligible,key=lambda m:(dev[m]["8"]["hit_pct"],dev[m]["8"]["roi"])) if eligible else "baseline"
    report={"research_only":True,"retrospective":True,"requested":[START,END],"actual_range":[rows[0]["day"],rows[-1]["day"]],"db_entry_target_n":target_n,"archive_target_n":len(target),"scored_n":len(rows),"periods":periods,"all":overall,"monthly":{m:compare([r for r in rows if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rows})},"venue":{str(v):compare([r for r in rows if r["venue"]==v]) for v in range(1,25)},"development":dev,"holdout":hold,"development_selected":selection,"holdout_both_improved":selection!="baseline" and better(hold,selection),"holdout_ci":{m:boot(holdout,m) for m in VARIANTS if m!="baseline"},"unresolved":missing,"limitations":["Same 13500 normal verified settlement cohort; no race filtering by score, odds or outcome.","X-family historical reference, not December frozen X20; compare joint exclusion, skill/course and recent form, conditional rank calibration, learned component mixture, and combinations. All coefficients use only earlier months.","Development September-October, evaluation November-December 5; historical cohort previously examined, not genuinely prospective. No automatic production promotion.","No refunds, historical exhibition timestamps not individually verified; no real wagering."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,separators=(",",":"))
    print(json.dumps({k:v for k,v in report.items() if k not in ("venue","unresolved","monthly","development","holdout")},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
