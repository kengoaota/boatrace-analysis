"""Fixed saved axes; change only 8-ticket candidate scope. Research only."""
import argparse,collections,gzip,itertools,json,re,sqlite3,unicodedata
from pathlib import Path

ORDERS=list(itertools.permutations(range(1,7),3))
AXES=("baseline","full_shrunk")
SCOPES=("12_to_8","24_to_8")
def metric(rows):
    n=len(rows);hits=sum(r["hit"] for r in rows);paid=sum(r["paid"] for r in rows);stake=n*800
    return {"n":n,"hits":hits,"hit_pct":100*hits/n if n else None,"stake":stake,"paid":paid,"profit":paid-stake,"roi":100*paid/stake if stake else None,"excluded_ticket_n":sum(r["excluded_ticket_n"] for r in rows),"excluded_hits":sum(r["excluded_hit"] for r in rows)}
def summarize(rows):
    return {a:{scope:metric([r["variants"][a][scope] for r in rows]) for scope in SCOPES} for a in AXES}
def main(a):
    with gzip.open(a.rows,"rt",encoding="utf8") as f:src=json.load(f)
    assert len(src)==13500
    wins=collections.defaultdict(set);fin=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-08-01' AND '2026-12-11' AND market IN ('3連単','３連単') AND yen>0"):
            nums=re.findall("[1-6]",unicodedata.normalize("NFKC",c))
            if len(nums)==len(set(nums))==3:wins[d,int(v),int(r)].add((tuple(map(int,nums)),int(y)))
        for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN '2026-08-01' AND '2026-12-11'"):
            try:fin[d,int(v),int(r)].add((int(l),int(f)))
            except (ValueError,TypeError):pass
    settled={}
    for k,w in wins.items():
        fs=fin[k]
        if len(w)==1 and len(fs)==6 and {x[0] for x in fs}=={1,2,3,4,5,6} and {x[1] for x in fs}=={1,2,3,4,5,6}:
            o,y=next(iter(w))
            if o==tuple(l for l,f in sorted(fs,key=lambda x:x[1])[:3]):settled[k]=(o,y)
    history=sorted(settled.items());h=0;national=collections.Counter();local=collections.defaultdict(collections.Counter);rows=[]
    for row in sorted(src,key=lambda x:(x["day"],x["venue"],x["race"])):
        d,v,r=row["day"],int(row["venue"]),int(row["race"]);k=(d,v,r)
        while h<len(history) and history[h][0][0]<d:
            hk,(o,y)=history[h];national[o]+=1;local[hk[1]][o]+=1;h+=1
        o,y=settled[k];assert o==tuple(row["actual"]) and sum(national.values())==row["history_n"]
        out={}
        for name in AXES:
            old=row["variants"][name];axis=set(old["axis"]);ex=set(old["excluded"])
            assert len(axis)==len(ex)==2 and not axis.intersection(ex)
            t24=[t for t in ORDERS if axis.issubset(t)]
            t24.sort(key=lambda t:(-national[t]-2*local[v][t],t))
            t12=[t for t in t24 if not ex.intersection(t)]
            assert len(t24)==24 and len(t12)==12
            out[name]={}
            for scope,ts in (("12_to_8",t12[:8]),("24_to_8",t24[:8])):
                hit=o in ts;excluded_n=sum(bool(ex.intersection(t)) for t in ts)
                out[name][scope]={"hit":int(hit),"paid":y if hit else 0,"excluded_ticket_n":excluded_n,"excluded_hit":int(hit and bool(ex.intersection(o))),"tickets":["".join(map(str,t)) for t in ts]}
            assert out[name]["12_to_8"]["hit"]==old["hits"][2] and out[name]["12_to_8"]["paid"]==old["paid"][2]
        rows.append({"day":d,"venue":v,"race":r,"variants":out})
    all_=summarize(rows)
    assert all_["baseline"]["12_to_8"]["hits"]==5007 and all_["baseline"]["12_to_8"]["paid"]==8487330
    assert all_["full_shrunk"]["12_to_8"]["hits"]==5042 and all_["full_shrunk"]["12_to_8"]["paid"]==8501120
    report={"research_only":True,"retrospective":True,"source_axis_run":48786398534,"scored_n":len(rows),"actual_range":[rows[0]["day"],rows[-1]["day"]],"all":all_,"monthly":{m:summarize([r for r in rows if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rows})},"development":summarize([r for r in rows if r["day"]<"2026-11-01"]),"holdout":summarize([r for r in rows if r["day"]>="2026-11-01"]),"venue":{str(v):summarize([r for r in rows if r["venue"]==v]) for v in range(1,25)},"limitations":["Same saved historical axes, exclusions and normal 13500-race cohort; no model retraining or race selection. Prior-day national + 2*venue order counts, unchanged tie-break, only scope changes.","Historical reference not prospective frozen X20; same previously inspected cohort; no real wagers, no refunds, no automatic promotion."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,separators=(",",":"))
    print(json.dumps({k:v for k,v in report.items() if k!="venue"},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("rows","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
