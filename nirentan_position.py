"""Chronological two-order models using official pre-race B archives and K payouts.
Research only: no current market odds, no production writes or tuning on scored results.
"""
import collections as C
import datetime as dt
import hashlib
import json
import re
import tempfile
from pathlib import Path
import numpy as np
from model import archives as ar
from nirentan_annual import git, read, obj, strict_k, PAIRS

START,END=dt.date(2026,1,1),dt.date(2026,12,13)
I=np.array([a-1 for a,b in PAIRS]); J=np.array([b-1 for a,b in PAIRS])
PINDEX={t:i for i,t in enumerate(PAIRS)}
GRADE={"A1":1.0,"A2":0.67,"B1":0.33,"B2":0.0}
K=30
WARMUP=1000
# Fixed before evaluation; one chronological update per batch, four gradient steps.
ETA=.12
RIDGE=.002
STEPS=4

def softmax(z,axis=-1):
    q=np.exp(z-np.max(z,axis=axis,keepdims=True))
    return q/q.sum(axis=axis,keepdims=True)

def features(boats):
    arr=np.array([[GRADE[boats[l][2]],boats[l][3]/7,boats[l][4]/7,
                  boats[l][5]/40,boats[l][6]/40] for l in range(1,7)],dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr<0) or np.any(arr>3):
        return None
    # Relative strengths only: grade, national/local win rates, motor and boat rates.
    centered=arr-arr.mean(axis=0)
    ranks=np.zeros_like(arr)
    for c in range(arr.shape[1]):
        ranks[:,c]=((arr[:,c,None]>arr[None,:,c]).sum(axis=1)-(arr[:,c,None]<arr[None,:,c]).sum(axis=1))/5
    return np.concatenate([centered,ranks],axis=1)

def load(refs):
    indexes={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs}
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/"official.lzh"
        for k in range((END-START).days+1):
            d=START+dt.timedelta(days=k); day=str(d)
            meta=C.Counter()
            def unpack(kind,parser):
                name=f"raw/{day}/{kind}{d:%y%m%d}.lzh"
                ref=next((r for r in refs if name in indexes[r]),None)
                if ref is None:return None
                b=read(ref,name);m=f"raw/{day}/manifest.json"
                if m in indexes[ref]:
                    sha=obj(ref,m).get("files",{}).get(kind,{}).get("sha256")
                    if sha and hashlib.sha256(b).hexdigest()!=sha:raise ValueError("SHA mismatch "+name)
                path.write_bytes(b)
                return parser(ar.text(path))
            b=unpack("B",ar.program)
            k=unpack("K",ar.results)
            if b is None or k is None:
                meta["missing_archive"]=1
                yield day,meta,[]
                continue
            meta["listed"]=len(set(b)|set(k))
            data=[]
            for key in sorted(set(b)|set(k)):
                if key not in b or key not in k:
                    meta["missing_entry_or_result"]+=1;continue
                boats=b[key];lanes,pay,_=k[key]
                hit=strict_k(lanes,pay)
                if hit is None:
                    meta["nonstandard_or_missing_payout"]+=1;continue
                if set(boats)!=set(range(1,7)) or set(lanes)!=set(boats) or any(boats[l][0]!=lanes[l][0] for l in boats):
                    meta["entry_identity_mismatch"]+=1;continue
                try:x=features(boats)
                except (ValueError,KeyError,TypeError):x=None
                if x is None:
                    meta["invalid_features"]+=1;continue
                data.append((key[0],key[1],x,PINDEX[hit[0]],hit[1]))
            meta["verified"]=len(data)
            yield day,meta,data

class RankStats:
    def __init__(self):
        self.n=0;self.hit=np.zeros(K,dtype=np.int64);self.paid=np.zeros(K,dtype=np.int64)
        self.max=np.zeros(K,dtype=np.int64);self.logloss=0.;self.brier=0.
    def add(self,p,y,paid):
        # Stable pair order for tied probabilities.
        order=np.argsort(-p,kind="stable")
        rank=int(np.flatnonzero(order==y)[0])
        self.n+=1;self.hit[rank]+=1;self.paid[rank]+=paid
        self.max[rank]=max(self.max[rank],paid)
        self.logloss-=np.log(max(float(p[y]),1e-15))
        self.brier+=float(np.sum(p*p)-2*p[y]+1)
    def report(self):
        hits=np.cumsum(self.hit);paid=np.cumsum(self.paid);largest=np.maximum.accumulate(self.max)
        rows={}
        for k in range(1,K+1):
            n=self.n;h=int(hits[k-1]);y=int(paid[k-1]);m=int(largest[k-1]);stake=n*k*100
            rows[str(k)]=dict(n=n,points=k,hits=h,hit_pct=100*h/n,stake=stake,paid=y,profit=y-stake,
                roi=100*y/stake,mean_hit_odds=y/(100*h) if h else None,
                largest_payout_share=m/y if y else None,
                roi_excluding_largest_race=(y-m)/((n-1)*k) if n>1 else None)
        return dict(n=self.n,mean_logloss=self.logloss/self.n,mean_brier=self.brier/self.n,points=rows)

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive")]
    national=np.ones(K)
    venues=np.zeros((25,K))
    # Pair model: direct 30-category softmax; factorized: first and conditional second.
    wjoint=np.zeros(30);wfirst=np.zeros(10);wsecond=np.zeros(30)
    # All three models use the same preceding-day venue prior.
    metrics=C.defaultdict(lambda:C.defaultdict(RankStats))
    days={};trained=0;model_names=["national_prior","venue_prior","direct_pair","first_then_second"]
    for day,meta,rows in load(refs):
        days[day]=dict(meta)
        if not rows:continue
        v=np.array([r[0] for r in rows])
        x=np.stack([r[2] for r in rows])
        y=np.array([r[3] for r in rows])
        pay=np.array([r[4] for r in rows])
        n=len(rows);idx=np.arange(n)
        first=I[y];second=J[y]
        # Pair features: first, second, and their interactions.
        a=x[:,I,:];b=x[:,J,:];xp=np.concatenate([a,b,a*b],axis=-1)
        prior_global=national/national.sum()
        vp=venues[v]+200*prior_global
        vp=vp/vp.sum(axis=1,keepdims=True)
        logvp=np.log(vp)
        prior_first=vp.reshape(n,6,5).sum(axis=2)
        logfirst=np.log(prior_first)
        logcond=np.log(vp.reshape(n,6,5)/prior_first[:,:,None])
        def predict_joint():
            return softmax(logvp+np.einsum("nkd,d->nk",xp,wjoint))
        def predict_factor():
            p1=softmax(logfirst+np.einsum("nld,d->nl",x,wfirst))
            p2=softmax(logcond+np.einsum("nkd,d->nk",xp,wsecond).reshape(n,6,5),axis=2)
            return (p1[:,:,None]*p2).reshape(n,30),p1,p2
        if trained>=WARMUP:
            predictions=[np.broadcast_to(prior_global,(n,K)),vp,predict_joint(),predict_factor()[0]]
            for name,pr in zip(model_names,predictions):
                for j in range(n):
                    for bucket in ("overall",day[:7],f"venue_{v[j]:02d}"):
                        metrics[name][bucket].add(pr[j],int(y[j]),int(pay[j]))
            days[day]["scored"]=n
        else:
            days[day]["warmup"]=n
        # Update only after all predictions for the day have been evaluated.
        second_idx=y%5
        for _ in range(STEPS):
            pj=predict_joint()
            e=pj.copy();e[idx,y]-=1
            wjoint-=ETA*(np.einsum("nk,nkd->d",e,xp)/n+RIDGE*wjoint)
            _,p1,p2=predict_factor()
            e1=p1.copy();e1[idx,first]-=1
            wfirst-=ETA*(np.einsum("nl,nld->d",e1,x)/n+RIDGE*wfirst)
            e2=p2[idx,first,:].copy();e2[idx,second_idx]-=1
            xf=xp.reshape(n,6,5,30)[idx,first,:,:]
            wsecond-=ETA*(np.einsum("nk,nkd->d",e2,xf)/n+RIDGE*wsecond)
        np.add.at(national,y,1)
        np.add.at(venues,(v,y),1)
        trained+=n
    result=dict(research_only=True,production_eligible=False,range=[str(START),str(END)],
        input_sha=refs,days=days,counts=dict(C.Counter({k:sum(d.get(k,0) for d in days.values()) for k in
        ("listed","verified","warmup","scored","missing_archive","missing_entry_or_result","nonstandard_or_missing_payout","entry_identity_mismatch","invalid_features")})),
        config=dict(eta=ETA,ridge=RIDGE,steps=STEPS,warmup=WARMUP,venue_prior_strength=200),
        models={name:{k:s.report() for k,s in bs.items()} for name,bs in metrics.items()},
        limitations=["Official B program features only, not verified ten-minute snapshots.",
        "Missing B/K archives and nonstandard races excluded explicitly. No odds input.",
        "Fixed online research parameters; this is a new retrospective model, not historical live forecasts.",
        "No automatic selection of point count or production promotion."])
    Path("nirentan_position.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("COUNTS",json.dumps(result["counts"]))
    for name,m in result["models"].items():
        s=m["overall"]
        print("MODEL",name,"n",s["n"],"logloss",s["mean_logloss"])
        for k in (1,2,3,4,5,6,8,10,12,20,30):
            x=s["points"][str(k)]
            print("POINTS",name,k,"hits",x["hits"],"roi",x["roi"],"profit",x["profit"])

if __name__=="__main__":
    main()
