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
        ex,axis,ts=tickets(q[i],national,local[v]);o,y=settled[k];hits=[o in t for t in ts]
        rows.append({"day":d,"venue":v,"race":r,"axis":axis,"excluded":ex,"actual":o,"tickets8":ts[2],"hits":hits,"paid":[y if x else 0 for x in hits],"history_n":sum(national.values())})
    report={"research_only":True,"retrospective":True,"method":"X-family mean with forward monthly venue calibration; fixed production axis rule","requested":[START,END],"actual_range":[rows[0]["day"],rows[-1]["day"]],"db_entry_target_n":target_n,"archive_target_n":len(target),"scored_n":len(rows),"periods":periods,"all":metrics(rows),"monthly":{m:metrics([r for r in rows if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rows})},"venue":{str(v):metrics([r for r in rows if r["venue"]==v]) for v in range(1,25)},"unresolved":missing,"limitations":["Historical reference, not original December frozen X20; same five components and axis algorithm, monthly venue calibration fitted on earlier dates only. Components fitted through August, base G through June.","August 1 warm-up for cumulative order counts instead of December 1; no same-day results.","Only complete normal official settlements with matching prediction archive; no odds, no refunds, no wagering; archive has incomplete coverage and historical exhibition publication timestamps not individually verified.","Historical cohort previously examined; not untouched prospective evidence. No production promotion."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,separators=(",",":"))
    print(json.dumps({k:v for k,v in report.items() if k not in ("venue","unresolved")},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
