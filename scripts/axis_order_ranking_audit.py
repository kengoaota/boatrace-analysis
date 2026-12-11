"""Retrospective diagnostic of fixed-axis order ranking, same 13500 settlements."""
import argparse,collections,gzip,json,re,sqlite3,unicodedata
from pathlib import Path
import numpy as np
from axis_confidence_replay import MODELS,ORD,key,readgz
ORDER=np.asarray(ORD)
def metric(rows):
    n=len(rows);hits=sum(x[0] for x in rows);paid=sum(x[1] for x in rows);stake=n*800
    return dict(n=n,hits=hits,hit_pct=100*hits/n,stake=stake,paid=paid,profit=paid-stake,roi=100*paid/stake,axis_capture_pct=100*hits/sum(x[2] for x in rows) if sum(x[2] for x in rows) else None)
def rank(scores,ids):
    return np.asarray(sorted(ids,key=lambda i:(-float(scores[i]),int(i))))
def main(a):
    axes=readgz(a.axes);saved={key(x):x for x in readgz(a.scope)}
    assert len(axes)==len(saved)==13500
    g=np.load(a.independent,allow_pickle=False);ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g["keys"])}
    assert len(ix)==len(g["keys"])
    stack=[]
    for m in MODELS:
        p=g["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        stack.append(p/p.sum(1,keepdims=True))
    stack=np.asarray(stack);mean=stack.mean(0)
    # Position-marginal product, restricted to valid distinct-lane orders.
    marg=np.stack([np.stack([mean[:,ORDER[:,j]==l].sum(1) for l in range(1,7)],axis=1) for j in range(3)],axis=1)
    pos=np.prod(np.stack([marg[:,j,ORDER[:,j]-1] for j in range(3)],axis=1),axis=1)
    wins=collections.defaultdict(set);fin=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-08-01' AND '2026-12-05' AND market IN ('3連単','３連単') AND yen>0"):
            nums=re.findall("[1-6]",unicodedata.normalize("NFKC",c))
            if len(nums)==len(set(nums))==3:wins[d,int(v),int(r)].add((tuple(map(int,nums)),int(y)))
        for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN '2026-08-01' AND '2026-12-05'"):
            try:fin[d,int(v),int(r)].add((int(l),int(f)))
            except (ValueError,TypeError):pass
    settled={}
    for k,w in wins.items():
        fs=fin[k]
        if len(w)==1 and len(fs)==6 and {x[0] for x in fs}==set(range(1,7)) and {x[1] for x in fs}==set(range(1,7)):
            o,y=next(iter(w))
            if o==tuple(l for l,f in sorted(fs,key=lambda x:x[1])[:3]):settled[k]=(o,y)
    hist=sorted(settled.items());h=0;national=collections.Counter();local=collections.defaultdict(collections.Counter)
    data=collections.defaultdict(lambda:collections.defaultdict(list));score_deltas=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0,0]))
    for row in sorted(axes,key=key):
        k=key(row);d,v,r=k;i=ix[k];o,y=settled[k];assert tuple(row["actual"])==o and tuple(ORD[int(g["truth3t"][i])])==o
        while h<len(hist) and hist[h][0][0]<d:
            hk,(ho,hy)=hist[h];national[ho]+=1;local[hk[1]][ho]+=1;h+=1
        assert sum(national.values())==row["history_n"]
        freq=np.array([national[t]+2*local[v][t] for t in ORD],dtype=float)
        for ax in ("baseline","full_shrunk"):
            arow=row["variants"][ax];axis=set(arow["axis"]);ex=set(arow["excluded"])
            for scope in (12,24):
                ids=[j for j,t in enumerate(ORD) if axis.issubset(t) and (scope==24 or not ex.intersection(t))]
                assert len(ids)==scope
                f=rank(freq,ids);p=rank(mean[i],ids)
                # Fixed equal-weight rank fusion; no optimization on observed payouts.
                fusion=np.zeros(120);fusion[f]=np.arange(scope,0,-1);fusion[p]+=np.arange(scope,0,-1)
                variants={"frequency":f,"joint_probability":p,"position_marginals":rank(pos[i],ids),"independent_position_model":rank(stack[MODELS.index("G_independent_positions"),i],ids),"frequency_probability_rank_mean":rank(fusion,ids),"exhibition_probability":rank(stack[MODELS.index("C_exhibition"),i],ids)}
                base=saved[k]["variants"][ax][f"{scope}_to_8"]
                assert ["".join(map(str,ORD[j])) for j in f[:8]]==base["tickets"]
                covered=int(o in [ORD[j] for j in ids])
                for name,ranking in variants.items():
                    hit=int(o in [ORD[j] for j in ranking[:8]])
                    assert hit<=covered
                    group=f"{ax}_{scope}_{name}"
                    data[d][group].append((hit,hit*y,covered))
                    z=score_deltas[d][group];z[0]+=1;z[1]+=hit-base["hit"];z[2]+=hit*y-base["paid"]
    def summarize(days):
        x=collections.defaultdict(list)
        for d in days:
            for group,rows in data[d].items():x[group].extend(rows)
        return {g:metric(z) for g,z in x.items()}
    all_=summarize(data);assert len(all_)==24 and all(x["n"]==13500 for x in all_.values())
    assert all_["full_shrunk_12_frequency"]["paid"]==8501120 and all_["full_shrunk_24_frequency"]["hits"]==5273
    dev=summarize([d for d in data if d<"2026-11-01"]);hold=summarize([d for d in data if d>="2026-11-01"])
    report={"research_only":True,"range":["2026-09-01","2026-12-05"],"n":13500,"all":all_,"development":dev,"holdout":hold,"monthly":{m:summarize([d for d in data if d.startswith(m)]) for m in ("2026-09","2026-10","2026-11","2026-12")},"paired_daily_deltas":score_deltas,"limitations":["Fixed saved axes and exclusion sets; each group includes the identical 13500 races and eight distinct orders at a hypothetical 100 yen each. No odds, actual wagering, production changes or payout-based parameter optimization. Exhibition model is a proxy for race-specific information, not a validated tactical race-development model. Prior-day frequencies use only settled earlier dates; archived model probabilities reused. Historical exhibition publication times not individually verified. November-December is a chronological evaluation subset of previously examined historical data, not untouched prospective evidence."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"n":13500,"all":all_,"holdout":hold},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("axes","scope","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
