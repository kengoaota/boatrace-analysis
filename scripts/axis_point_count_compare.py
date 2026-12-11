"""Compare historical single-order probability references and saved axis baskets on identical settlements."""
import argparse,collections,gzip,json,re,sqlite3,unicodedata
from pathlib import Path
import numpy as np
from axis_confidence_replay import MODELS,ORD,key
def metrics(rows):
    n=len(rows);stake=sum(x[0] for x in rows);hits=sum(x[1] for x in rows);paid=sum(x[2] for x in rows)
    return dict(n=n,hits=hits,hit_pct=100*hits/n if n else None,stake=stake,paid=paid,profit=paid-stake,roi=100*paid/stake if stake else None)
def main(a):
    with gzip.open(a.axes,"rt",encoding="utf8") as f:axes=json.load(f)
    with gzip.open(a.scope,"rt",encoding="utf8") as f:scope={key(x):x for x in json.load(f)}
    assert len(axes)==len(scope)==13500 and len({key(x) for x in axes})==13500
    g=np.load(a.independent,allow_pickle=False)
    ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g["keys"])}
    assert len(ix)==len(g["keys"])
    ps=[]
    for m in MODELS:
        p=g["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        ps.append(p/p.sum(1,keepdims=True))
    top={m:np.argmax(p,axis=1) for m,p in zip(MODELS,ps)}
    top["six_model_mean"]=np.argmax(np.mean(ps,axis=0),axis=1)
    wins=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-09-01' AND '2026-12-05' AND market IN ('3連単','３連単') AND yen>0"):
            nums=re.findall("[1-6]",unicodedata.normalize("NFKC",c))
            if len(nums)==len(set(nums))==3:wins[d,int(v),int(r)].add((tuple(map(int,nums)),int(y)))
    data=collections.defaultdict(list);daily=collections.defaultdict(lambda:collections.defaultdict(list));venue=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in sorted(axes,key=key):
        k=key(r);actual=tuple(r["actual"])
        assert len(wins[k])==1
        o,y=next(iter(wins[k]));assert o==actual
        i=ix[k];assert tuple(ORD[int(g["truth3t"][i])])==actual
        row={}
        for m,arr in top.items():
            h=int(tuple(ORD[int(arr[i])])==actual);row["one_"+m]=(100,h,y*h)
        for ax in ("baseline","full_shrunk"):
            v=r["variants"][ax]
            for j,n in enumerate((24,12,8)):
                h=int(v["hits"][j]);paid=int(v["paid"][j]);assert paid==h*y
                row[f"{ax}_{n}"]=(n*100,h,paid)
            z=scope[k]["variants"][ax]["24_to_8"];h=int(z["hit"]);paid=int(z["paid"]);assert paid==h*y
            row[f"{ax}_24_to_8"]=(800,h,paid)
        for m,z in row.items():
            data[m].append(z);daily[k[0]][m].append(z);venue[k[1]][m].append(z)
    def summar(d):return {m:metrics(x) for m,x in d.items()}
    def dates(predicate):
        out=collections.defaultdict(list)
        for d,rs in daily.items():
            if predicate(d):
                for m,x in rs.items():out[m].extend(x)
        return summar(out)
    overall=summar(data);assert all(v["n"]==13500 for v in overall.values())
    assert overall["baseline_24"]["hits"]==7641 and overall["full_shrunk_8"]["paid"]==8501120
    report={"research_only":True,"n":13500,"range":["2026-09-01","2026-12-05"],"all":overall,"monthly":{m:dates(lambda d:d.startswith(m)) for m in ("2026-09","2026-10","2026-11","2026-12")},"holdout":dates(lambda d:d>="2026-11-01"),"venue":{str(v):summar(z) for v,z in venue.items()},"limitations":["One-point references are argmax of six archived probability models and their normalized equal-weight mean, not exact deployed legacy/current single-order forecasts. All comparisons share the normal settlement cohort. Historical retrospective data, not a prospective test. No new fitting, odds filtering, wager or production changes. Each point is 100 yen; all verified payouts included."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"n":13500,"all":overall},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("axes","scope","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
