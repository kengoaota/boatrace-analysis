"""Market-shape audit: historical distributions separated from timestamped observations.
No model fitting, no simulated wagering or future data as prediction inputs."""
import collections as C
import json
import math
import re
from pathlib import Path
from nirentan_annual import collect, git, START, END, PAIRS, TRIPLES
from nirentan_marginal import blobs,time
from nirentan_december_backtest import load,matrix

def normalize(q):
    w={t:1/v for t,v in q.items()};s=sum(w.values())
    return {t:v/s for t,v in w.items()}

def add(c,p,win):
    rank=sorted(p,key=lambda t:(-p[t],t))
    h=rank[0];pr=sum(v for t,v in p.items() if t[0]==1)
    c.update(n=1,top1_hit=int(h==win),top3_hit=int(win in rank[:3]),top5_hit=int(win in rank[:5]),
        lane1_won=int(win[0]==1),lane1_mass=pr,top_mass=p[h],
        top1_predicted_lane1=int(h[0]==1),logloss=-math.log(max(p[win],1e-15)),
        winner_rank=rank.index(win)+1)

def summarize(c):
    n=c["n"]
    if not n:return dict(c)
    return dict(c,top1_pct=100*c["top1_hit"]/n,top3_pct=100*c["top3_hit"]/n,
       top5_pct=100*c["top5_hit"]/n,lane1_win_pct=100*c["lane1_won"]/n,
       lane1_mass_pct=100*c["lane1_mass"]/n,top1_mass_pct=100*c["top_mass"]/n,
       mean_logloss=c["logloss"]/n,mean_winner_rank=c["winner_rank"]/n)

def bins(p):
    z=sorted(p.values(),reverse=True);gap=z[0]/z[1]
    yield "all"
    yield "gap/"+("1.0-1.2" if gap<1.2 else "1.2-1.5" if gap<1.5 else "1.5-2" if gap<2 else "2-3" if gap<3 else "3+")
    yield "top1_mass/"+str(min(9,int(z[0]*10)))
    yield "top5_mass/"+str(min(9,int(sum(z[:5])*10)))
    yield "lane1_mass/"+str(min(9,int(sum(v for t,v in p.items() if t[0]==1)*10)))
    entropy=-sum(v*math.log(v) for v in p.values())/math.log(30)
    yield "entropy/"+str(min(9,int(entropy*10)))

def parse_quote(q,keys):
    try:
        vals={tuple(map(int,k.split("-"))):v for k,v in q.items()}
        if set(vals)!=set(keys) or not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in vals.values()):return None
        return vals
    except (TypeError,ValueError,AttributeError):return None

def observed(x,cut,planned,keys):
    if x.get("status")!="saved" or x.get("closing"):return None
    a,b,c=(time(x.get(k)) for k in ("fetched_at","publisher_at","deadline"))
    if not a or not b or c!=cut or not b<=a<cut or not 0<=(a-planned).total_seconds()<=55:return None
    q=parse_quote(x.get("odds"),keys)
    return (q,a,b) if q else None

def compare(c,p,q,win):
    c.update(n=1,total_variation=.5*sum(abs(p[t]-q[t]) for t in p),
        top1_disagree=int(max(p,key=p.get)!=max(q,key=q.get)),
        exacta_logloss=-math.log(max(p[win],1e-15)),trifecta_logloss=-math.log(max(q[win],1e-15)),
        actual_winner_delta=q[win]-p[win])

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live")]
    _,official=collect(refs[:2],refs[2],START,END)
    hist=C.defaultdict(C.Counter);coverage=C.Counter();daily=C.defaultdict(C.Counter)
    for path in sorted(Path("baseline").glob("*.json.gz")):
        d=path.name[:10];rows=load(path).get("races",{})
        for k,row in rows.items():
            rkey=tuple(map(int,k.split("-")));result=official.get(d,{}).get(rkey)
            if result is None:coverage["no_verified_result"]+=1;continue
            q=matrix(row)
            if q is None:coverage["incomplete"]+=1;continue
            win,yen=result;p=normalize(q)
            coverage["historical_complete"]+=1
            if abs(q[win]*100-yen)>1:coverage["winner_quote_mismatch"]+=1
            for b in bins(p):
                add(hist[b],p,win)
                add(hist["month/"+d[:7]+"/"+b],p,win)
    # Strict live snapshots, new combined exacta fields only, not historical odds.
    paths=[p for p in git("ls-tree","-r","--name-only",refs[2],"live").decode().splitlines()
        if re.fullmatch(r"live/2026-12-\d\d/timed/\d\d-\d\d/\d{4}-(20|15|10|08)\.json",p)
        and p.split("/")[1]>="2026-12-14"]
    timed=C.defaultdict(C.Counter);cross=C.defaultdict(C.Counter);change=C.defaultdict(C.Counter);samples=C.defaultdict(dict);ex=C.defaultdict(C.Counter)
    import datetime as dt
    for path,row in blobs(refs[2],paths):
        if not isinstance(row,dict):continue
        d,_,k,filename=path.split("/")[1:]
        slot=int(filename[-7:-5]);cut=time(row.get("deadline"));planned=time(row.get("planned_at"))
        if not cut or not planned or cut-planned!=dt.timedelta(minutes=slot):continue
        pages=row.get("pages",{});x=pages.get("odds2tf",{}).get("exacta",{})
        o=observed(x,cut,planned,PAIRS)
        if not o:coverage["timed_exacta_missing_or_invalid"]+=1;continue
        q,a,b=o;p=normalize(q);coverage["timed_exacta_valid"]+=1
        samples[(d,k,cut)][slot]=(p,a,b)
        result=official.get(d,{}).get(tuple(map(int,k.split("-"))))
        if result:
            for bin in bins(p):add(timed[f"{slot}/{bin}"],p,result[0])
        z=observed(pages.get("odds3t",{}),cut,planned,TRIPLES)
        if z:
            qq,aa,bb=z
            if abs((a-aa).total_seconds())<=60 and abs((b-bb).total_seconds())<=60:
                cov=C.Counter();p3=normalize(qq)
                for t,val in p3.items():cov[t[:2]]+=val
                coverage["timed_cross_matched"]+=1
                c=cross[str(slot)]
                c.update(n=1,total_variation=.5*sum(abs(p[t]-cov[t]) for t in p),
                    top1_disagree=int(max(p,key=p.get)!=max(cov,key=cov.get)))
                if result:compare(cross[str(slot)+"/with_result"],p,cov,result[0])
            else:coverage["timed_cross_skew"]+=1
        preview=pages.get("beforeinfo",{});at=time(preview.get("fetched_at"))
        if at and at<=a<cut and preview.get("status")=="saved":
            try:
                ts={int(v["boat"]):float(v["exhibition_time"]) for v in preview["preview"]["boats"]}
                if set(ts)==set(range(1,7)) and all(math.isfinite(v) and 5<v<9 for v in ts.values()):
                    first={i:sum(v for t,v in p.items() if t[0]==i) for i in range(1,7)}
                    e=ex[str(slot)];leader=max(first,key=first.get);rank=sorted(ts,key=lambda i:(ts[i],i))
                    e.update(n=1,market_leader_not_exhibition_top3=int(leader not in rank[:3]),
                        market_lane1_top_exhibition_bottom3=int(leader==1 and 1 not in rank[:3]))
                    if result:e.update(result_n=1,leader_won=int(leader==result[0][0]))
            except (KeyError,ValueError,TypeError):pass
    for _,slots in samples.items():
        for a,b in ((20,15),(15,10),(10,8)):
            if a not in slots or b not in slots:continue
            p,x,_=slots[a];q,y,_=slots[b]
            if x>=y:continue
            c=change[f"{a}-{b}"]
            c.update(n=1,top1_change=int(max(p,key=p.get)!=max(q,key=q.get)),
                total_variation=.5*sum(abs(p[t]-q[t]) for t in p))
    result=dict(research_only=True,source_sha=refs,coverage=dict(coverage),
        historical_unknown={k:summarize(v) for k,v in hist.items()},
        timed={k:summarize(v) for k,v in timed.items()},
        cross={k:dict(v) for k,v in cross.items()},change={k:dict(v) for k,v in change.items()},
        exhibition={k:dict(v) for k,v in ex.items()},
        limitations=["Historical odds observation time unverified; descriptive market shape only.",
          "Timestamped exacta collection starts December 14. No imputed missing odds.",
          "Official results loaded through December 13 only; later timestamped rows may lack outcome labels.",
          "Cross-market comparison requires complete matrices and publisher/fetch skew <=60 seconds."])
    Path("nirentan_market_balance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("MARKET_COVERAGE",json.dumps(result["coverage"]))
    for k,v in result["historical_unknown"].items():
        if not k.startswith("month/"):print("MARKET_BIN",k,json.dumps(v))
    for k in ("cross","change","exhibition","timed"):print("MARKET_"+k.upper(),json.dumps(result[k]))
if __name__=="__main__":main()
