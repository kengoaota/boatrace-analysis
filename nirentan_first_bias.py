"""Annual first-position bias diagnostics, prior-day learning, research only."""
import collections as C
import json
from pathlib import Path
import numpy as np
from nirentan_position import load, softmax, I, J, PAIRS, RankStats, WARMUP, ETA, RIDGE, STEPS
from nirentan_annual import git

class FirstStats:
    def __init__(self):
        self.n=0;self.hits=0;self.actual=np.zeros(6,dtype=int);self.pred=np.zeros(6,dtype=int)
        self.correct=np.zeros(6,dtype=int);self.loss=0.;self.brier=0.;self.bins=C.defaultdict(C.Counter)
    def add(self,p,y):
        h=int(np.argmax(p));self.n+=1;self.hits+=int(h==y)
        self.actual[y]+=1;self.pred[h]+=1;self.correct[y]+=int(h==y)
        self.loss-=np.log(max(p[y],1e-15));self.brier+=float(np.sum(p*p)-2*p[y]+1)
        z=self.bins[min(9,int(p[0]*10))]
        z.update(n=1,won=int(y==0),predicted=float(p[0]))
    def report(self):
        return dict(n=self.n,accuracy=100*self.hits/self.n,logloss=self.loss/self.n,brier=self.brier/self.n,
            lanes=[dict(lane=i+1,actual=int(self.actual[i]),predicted=int(self.pred[i]),correct=int(self.correct[i]),
            recall=100*int(self.correct[i])/max(1,int(self.actual[i]))) for i in range(6)],
            lane1_calibration={str(k):dict(n=v["n"],actual_pct=100*v["won"]/v["n"],predicted_pct=100*v["predicted"]/v["n"]) for k,v in sorted(self.bins.items())})

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive")]
    national=np.ones(30);venue=np.zeros((25,30));w=np.zeros(10);w_inter=np.zeros(30);w2=np.zeros(30)
    trained=0;metrics=C.defaultdict(FirstStats);pairs=C.defaultdict(RankStats)
    buckets=C.defaultdict(C.Counter);coverage=C.Counter()
    for day,meta,rows in load(refs):
        coverage.update(meta)
        if not rows:continue
        v=np.array([r[0] for r in rows]);x=np.stack([r[2] for r in rows]);y=np.array([r[3] for r in rows]);pay=np.array([r[4] for r in rows])
        n=len(rows);idx=np.arange(n);first=I[y]
        xp=np.concatenate([x[:,I,:],x[:,J,:],x[:,I,:]*x[:,J,:]],axis=-1)
        prior=venue[v]+200*national/national.sum();prior/=prior.sum(axis=1,keepdims=True)
        pf=prior.reshape(n,6,5).sum(axis=2)
        lc=np.log(prior.reshape(n,6,5)/pf[:,:,None])
        # Lane groups allow skill effects to differ for inside and outside boats.
        group=np.eye(3)[np.array([0,1,1,2,2,2])]
        xf=(x[:,:,:,None]*group[None,:,None,:]).reshape(n,6,30)
        def pred():
            p0=softmax(np.log(pf)+np.einsum("nld,d->nl",x,w))
            p1=softmax(np.log(pf)+np.einsum("nld,d->nl",xf,w_inter))
            p2=softmax(lc+np.einsum("nkd,d->nk",xp,w2).reshape(n,6,5),axis=2)
            return p0,p1,p2
        p0,p1,p2=pred()
        if trained>=WARMUP:
            coverage["scored"]+=n
            for j in range(n):
                f=int(first[j]);lose=int(f!=0)
                # Feature ranks derived from the published entry: 1 is weakest, 6 strongest.
                for name,col in (("grade",0),("national_win",1),("local_win",2),("motor",3),("boat",4)):
                    rank=1+int(np.sum(x[j,:,col]<x[j,0,col]))
                    for k in (name+"/"+str(rank),name+"/top_tied" if x[j,0,col]==max(x[j,:,col]) else name+"/not_top"):
                        z=buckets[k];z.update(n=1,lane1_lost=lose)
                buckets[f"venue/{v[j]:02d}"].update(n=1,lane1_lost=lose)
                buckets[f"month/{day[:7]}"].update(n=1,lane1_lost=lose)
                for name,p in (("venue_prior",pf),("shared_strength",p0),("lane_group_strength",p1)):
                    for period in ("overall",day[:7]):
                        metrics[name,period].add(p[j],f)
                    q=(p[j,:,None]*p2[j]).reshape(30)
                    pairs[name].add(q,int(y[j]),int(pay[j]))
        else:coverage["warmup"]+=n
        # Train only once the entire day has been scored; no future information.
        for _ in range(STEPS):
            p0,p1,p2=pred()
            for p,feat,weights in ((p0,x,w),(p1,xf,w_inter)):
                e=p.copy();e[idx,first]-=1
                weights-=ETA*(np.einsum("nl,nld->d",e,feat)/n+RIDGE*weights)
            e=p2[idx,first,:].copy();e[idx,y%5]-=1
            z=xp.reshape(n,6,5,30)[idx,first,:,:]
            w2-=ETA*(np.einsum("nk,nkd->d",e,z)/n+RIDGE*w2)
        np.add.at(national,y,1);np.add.at(venue,(v,y),1);trained+=n
    res=dict(research_only=True,source_sha=refs,coverage=dict(coverage),
      first={f"{m}/{p}":s.report() for (m,p),s in metrics.items()},
      pair={m:s.report() for m,s in pairs.items()},
      descriptive={k:dict(c,lane1_loss_pct=100*c["lane1_lost"]/c["n"]) for k,c in buckets.items()},
      limitations=["Program B features only, no exhibition or timestamp-verified market data.",
      "Retrospective chronological research; not saved production forecasts.",
      "Group-specific parameters fixed before replay; no production selection. Descriptive associations are not causal."])
    Path("nirentan_first_bias.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
    print("FIRST_COVERAGE",json.dumps(res["coverage"]))
    for m in pairs:
        print("FIRST_MODEL",m,json.dumps(res["first"][m+"/overall"]))
        print("FIRST_PAIR",m,json.dumps({k:res["pair"][m]["points"][k] for k in ("1","2","3","5","8")}))
    print("FIRST_FACTORS",json.dumps({k:v for k,v in res["descriptive"].items() if not k.startswith(("venue/","month/"))}))
if __name__=="__main__":main()
