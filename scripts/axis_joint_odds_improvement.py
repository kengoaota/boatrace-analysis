"""Research only: fixed-size 24/12/8 paired comparisons, frozen inputs."""
import argparse,collections,json,math,re,sqlite3
from pathlib import Path
from itertools import combinations
import numpy as np
from axis_confidence_replay import MODELS,ORD,ORDER_INDEX,key,readgz
from axis_odds_expanded import snapshot,public_quotes,sample_quotes,biyori_quotes

PAIRS=list(combinations(range(1,7),2))
O=[set(x) for x in ORD]
P24={p:np.array([i for i,t in enumerate(O) if set(p)<=t]) for p in PAIRS}
P12={(p,ex):np.array([i for i in P24[p] if not O[i].intersection(ex)]) for p in PAIRS for ex in PAIRS if not set(p).intersection(ex)}
assert all(len(v)==24 for v in P24.values()) and all(len(v)==12 for v in P12.values())
def metric(z,n):
    N=len(z);h=sum(x[0] for x in z);paid=sum(x[1] for x in z);stake=N*n*100
    return dict(n=N,hits=h,hit_pct=100*h/N if N else None,stake=stake,paid=paid,roi=100*paid/stake if stake else None,profit=paid-stake)
def main(a):
    rows=readgz(a.axes);assert len(rows)==len({key(r) for r in rows})==13500
    g=np.load(a.independent,allow_pickle=False)
    ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g["keys"])}
    ps=[]
    for m in MODELS:
        p=g["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        ps.append(p/p.sum(1,keepdims=True))
    mean=np.mean(ps,axis=0);gp=ps[MODELS.index("G_independent_positions")]
    days=np.array([str(x[0]) for x in g["keys"]]);venues=np.array([int(x[1]) for x in g["keys"]]);truth=g["truth3t"].astype(int)
    wins=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-09-01' AND '2026-12-05' AND market IN ('3連単','３連単') AND yen>0"):
            t="".join(re.findall("[1-6]",str(c)))
            if t in ORDER_INDEX:wins[d,int(v),int(r)].add((ORDER_INDEX[t],int(y)))
    sources={"public_timestamp":public_quotes(a.public,a.index),"sample_label":sample_quotes(a.sample),"biyori_label":biyori_quotes(a.biyori)}
    records=collections.defaultdict(list);fits={};counts=collections.Counter()
    for r in sorted(rows,key=key):
        k=key(r);d,v,_=k;i=ix[k];actual=truth[i]
        assert tuple(r["actual"])==tuple(ORD[actual]) and len(wins[k])==1 and next(iter(wins[k]))[0]==actual
        y=next(iter(wins[k]))[1];month=d[:7]
        if month not in fits:
            prior=np.flatnonzero(days<month+"-01");assert len(prior)>=1000
            def norm(q):return q/q.sum(1,keepdims=True)
            t=min((.65,.8,1,1.25,1.5,2),key=lambda t:-np.log(norm(mean[prior].clip(1e-15)**(1/t))[np.arange(len(prior)),truth[prior]].clip(1e-15)).mean())
            q=norm(mean[prior].clip(1e-15)**(1/t))
            ratio=(np.bincount(truth[prior],minlength=120)+30)/(q.sum(0)+30)
            vr={}
            for vv in range(1,25):
                m=venues[prior]==vv
                vr[vv]=(np.bincount(truth[prior][m],minlength=120)+30*ratio)/(q[m].sum(0)+30)
            fits[month]=(t,vr)
        t,vr=fits[month];cal=mean[i].clip(1e-15)**(1/t)*vr[v];cal/=cal.sum()
        base=r["variants"]["full_shrunk"];bp=tuple(sorted(base["axis"]));be=tuple(sorted(base["excluded"]))
        assert (bp,be) in P12
        families={"baseline":(bp,be,mean[i])}
        for name,q in (("mean",mean[i]),("G",gp[i]),("calibrated",cal)):
            pair=max(P24,key=lambda p:float(q[P24[p]].sum()))
            ex=max((e for p,e in P12 if p==pair),key=lambda e:float(q[P12[pair,e]].sum()))
            joint=max(P12,key=lambda z:float(q[P12[z]].sum()))
            families[name+"_pair"]=(pair,ex,q)
            families[name+"_joint"]=(joint[0],joint[1],q)
        snap,_=snapshot(a.live,k)
        src="live_timestamp" if snap else next((s for s in sources if k in sources[s]),None)
        odds=snap[0] if snap else sources[src][k] if src else None
        if src:counts[src]+=1
        ov=np.array([odds["".join(map(str,o))] for o in ORD]) if odds else None
        def add(group,name,n,ids):
            assert len(ids)==len(set(ids))==n
            h=int(actual in ids)
            records[group,name,n].append((d,v,h,y*h))
        for name,(p,e,q) in families.items():
            ids24=P24[p];ids12=P12[p,e]
            add("all",name,24,ids24);add("all",name,12,ids12)
            add("all",name+"_prob",8,sorted(ids12,key=lambda j:(-q[j],j))[:8])
            if ov is not None:
                group="timestamp" if src.endswith("timestamp") else "label_only"
                for mode,power in (("prob",0),("mixed25",.25),("mixed50",.5),("value",1),("high_odds",None)):
                    score=ov if power is None else q*ov**power
                    ids=sorted(ids12,key=lambda j:(-score[j],j))[:8]
                    add(group,name+"_"+mode,8,ids)
    report={"research_only":True,"source_n":len(rows),"odds_sources":dict(counts),"groups":{},"limitations":["Previously inspected historical archive; not exact prospective X20. Historical timestamps verified only for timestamp cohort, source-label quotes separate. No race selection or final odds; normal settlements only. All stakes hypothetical. No automatic production promotion."]}
    for group in ("all","timestamp","label_only"):
        for n in (24,12,8):
            ms={name:rs for (gr,name,nn),rs in records.items() if gr==group and nn==n}
            if not ms:continue
            ref="baseline" if n!=8 else "baseline_high_odds" if group!="all" else "baseline_prob"
            # Historical selection uses September only; later dates are separate, previously examined diagnostics.
            split=lambda rs,dev:[(h,y) for d,v,h,y in rs if (d<"2026-10-01")==dev]
            dev={k:metric(split(rs,True),n) for k,rs in ms.items()}
            test={k:metric(split(rs,False),n) for k,rs in ms.items()}
            b=dev[ref];eligible=[k for k,m in dev.items() if m["n"] and m["hit_pct"]>b["hit_pct"] and m["roi"]>b["roi"]]
            chosen=max(eligible,key=lambda k:(dev[k]["roi"],dev[k]["hit_pct"],k)) if eligible else ref
            overall={k:metric([(h,y) for _,_,h,y in rs],n) for k,rs in ms.items()}
            assert len({z["n"] for z in overall.values()})==1
            b=test[ref];c=test[chosen]
            improved=bool(b["n"] and c["hit_pct"]>b["hit_pct"] and c["roi"]>b["roi"])
            perday={}
            for d in sorted({x[0] for x in ms[ref] if x[0]>="2026-10-01"}):
                v0=metric([(h,y) for dd,_,h,y in ms[ref] if dd==d],n)
                v1=metric([(h,y) for dd,_,h,y in ms[chosen] if dd==d],n)
                perday[d]=(v0["n"],v1["hits"]-v0["hits"],v1["paid"]-v0["paid"])
            ci=None
            if len(perday)>=5:
                arr=np.array(list(perday.values()),float);rng=np.random.default_rng(1213)
                boot=arr[rng.integers(0,len(arr),(2000,len(arr)))].sum(1)
                ci={"hit_pp":np.quantile(100*boot[:,1]/boot[:,0],[.025,.975]).tolist(),"roi_pp":np.quantile(boot[:,2]/(n*boot[:,0]),[.025,.975]).tolist()}
            report["groups"][f"{group}_{n}"]={"comparator":ref,"selected":chosen,"development":dev,"later":test,"all":overall,"later_both_improved":improved,"paired_day_ci":ci,"by_venue_selected_later":{str(v):metric([(h,y) for d,vv,h,y in ms[chosen] if d>="2026-10-01" and vv==v],n) for v in range(1,25)}}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:{"selected":v["selected"],"baseline":v["later"][v["comparator"]],"candidate":v["later"][v["selected"]],"both_improved":v["later_both_improved"]} for k,v in report["groups"].items()},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("axes","independent","db","live","out","public","index","sample","biyori"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
