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
VARIANTS=("baseline","prob_order","joint12","joint8","balanced","axis24")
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

def alternatives(p,ordered,national,local):
    ex,ax,ts=tickets(p,national,local)
    # Exact same axis and exclusions, only use race-specific conditional order.
    result={"baseline":(ex,ax,ts)}
    ranked=sorted(ts[1],key=lambda o:(-ordered[ORDER_INDEX[o]],o))
    result["prob_order"]=(ex,ax,(ts[0],ranked,ranked[:8]))
    pp=ordered[C12]
    ix=np.argsort(-pp,axis=1,kind="stable")
    chosen=np.take_along_axis(C12,ix,axis=1)
    p24=ordered[C24].sum(axis=1)
    p12=pp.sum(axis=1)
    p8=np.take_along_axis(pp,ix[:,:8],axis=1).sum(axis=1)
    for name,score in (("joint12",p12),("joint8",p8),("balanced",.3*p24+.3*p12+.4*p8),("axis24",p24)):
        # Scores contain no payout, odds or outcomes. Tie-break only on probability and enumeration.
        j=int(np.lexsort((np.arange(len(CANDIDATES)), -p8, -score))[0])
        e,a,c,_=CANDIDATES[j]
        result[name]=(e,a,([ORDERS[k] for k in c],[ORDERS[k] for k in chosen[j]],[ORDERS[k] for k in chosen[j,:8]]))
    return result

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
        for name,(ex,axis,ts) in alternatives(q[i],ordered,national,local[v]).items():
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
    report={"research_only":True,"retrospective":True,"requested":[START,END],"actual_range":[rows[0]["day"],rows[-1]["day"]],"db_entry_target_n":target_n,"archive_target_n":len(target),"scored_n":len(rows),"periods":periods,"all":overall,"monthly":{m:compare([r for r in rows if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rows})},"venue":{str(v):compare([r for r in rows if r["venue"]==v]) for v in range(1,25)},"development":dev,"holdout":hold,"development_selected":selection,"holdout_both_improved":selection!="baseline" and better(hold,selection),"holdout_ci":{m:boot(holdout,m) for m in VARIANTS if m!="baseline"},"unresolved":missing,"limitations":["Same 13500 normal verified settlement cohort; no race filtering by score, odds or outcome.","X-family monthly historical reference, not December frozen X20; conditional ordered probability uses frozen G and monthly-calibrated unordered distribution.","Development September-October, evaluation November-December 5; historical cohort previously examined, not genuinely prospective. No automatic production promotion.","No refunds, historical exhibition timestamps not individually verified; no real wagering."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,separators=(",",":"))
    print(json.dumps({k:v for k,v in report.items() if k not in ("venue","unresolved","monthly","development","holdout")},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
