"""Out-of-period retrospective audit using immutable preclose probabilities and fixed saved X20 axes."""
import argparse,collections,itertools,json,math,re,sqlite3,unicodedata
from pathlib import Path
from datetime import datetime,date,timedelta
import numpy as np
from axis_confidence_replay import MODELS,ORD
def read(p):return json.loads(p.read_text())
def norm(s):return unicodedata.normalize("NFKC",str(s)).strip()
def dt(s):
    x=datetime.fromisoformat(s)
    if x.tzinfo is None:raise ValueError("naive timestamp")
    return x
def result(p):
    j=read(p)
    if j.get("status")!="confirmed":raise ValueError("unconfirmed")
    fs=[];wins=[]
    for t in j["tables"]:
        if not t or not t[0]:continue
        h=list(map(norm,t[0]))
        if h[:3]==["着","枠","ボートレーサー"]:
            for r in t[1:]:
                if len(r)>=3 and norm(r[0]) in "123456" and len(norm(r[0]))==1 and norm(r[1]) in "123456" and len(norm(r[1]))==1:
                    fs.append((int(norm(r[0])),int(norm(r[1]))))
        if h[0]=="勝式":
            for r in t[1:]:
                if len(r)>=3 and norm(r[0])=="3連単":
                    o=tuple(map(int,re.findall("[1-6]",norm(r[1]))))
                    y=int(re.sub("[^0-9]","",norm(r[2])))
                    wins.append((o,y))
    if len(fs)!=6 or {f for f,l in fs}!=set(range(1,7)) or {l for f,l in fs}!=set(range(1,7)) or len(set(wins))!=1:raise ValueError("nonstandard result")
    o,y=wins[0]
    if o!=tuple(l for f,l in sorted(fs)[:3]) or y<=0:raise ValueError("payout mismatch")
    return o,y,dt(j["fetched_at"])
def check_prediction(j,k,cut,result_at):
    at=dt(j["calculated_at"])
    if j["key"]!=k or dt(j["cutoff"])!=cut or j["status"]!="saved" or j["odds_used"] is not False or not dt(j["entry_fetched_at"])<=at<cut<=result_at:raise ValueError("invalid prediction timing")
    if j.get("exhibition_fetched_at") and dt(j["exhibition_fetched_at"])>at:raise ValueError("exhibition timing")
    p=np.asarray(j["probabilities"],float)
    if p.shape!=(120,) or not np.isfinite(p).all() or (p<0).any() or p.sum()<=0:raise ValueError("invalid probabilities")
    return p/p.sum()
def metric(z):
    n=len(z);hits=sum(x[0] for x in z);paid=sum(x[1] for x in z);stake=800*n
    return dict(n=n,hits=hits,hit_pct=100*hits/n if n else None,stake=stake,paid=paid,profit=paid-stake,roi=100*paid/stake if stake else None)
def main(a):
    wins=collections.defaultdict(set);fin=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-08-01' AND '2026-12-05' AND market IN ('3連単','３連単') AND yen>0"):
            nums=re.findall("[1-6]",norm(c))
            if len(nums)==len(set(nums))==3:wins[d,int(v),int(r)].add((tuple(map(int,nums)),int(y)))
        for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN '2026-08-01' AND '2026-12-05'"):
            try:fin[d,int(v),int(r)].add((int(l),int(f)))
            except (TypeError,ValueError):pass
    national=collections.Counter();local=collections.defaultdict(collections.Counter)
    for (d,v,r),w in wins.items():
        fs=fin[d,v,r]
        if len(w)==1 and len(fs)==6 and {l for l,f in fs}==set(range(1,7)) and {f for l,f in fs}==set(range(1,7)):
            o,y=next(iter(w))
            if o==tuple(l for l,f in sorted(fs,key=lambda x:x[1])[:3]):national[o]+=1;local[v][o]+=1
    daily={};all_=collections.defaultdict(list);quality=collections.Counter()
    for d in (date(2026,12,6)+timedelta(days=i) for i in range(6)):
        ds=str(d);live=a.live/"live"/ds;source=a.pred/ds
        schedule=read(live/"schedule.json").get("races",{}) if (live/"schedule.json").exists() else {}
        counts=collections.Counter();rows=collections.defaultdict(list);settled=[]
        for k,sch in sorted(schedule.items()):
            counts["scheduled"]+=1
            v,r=map(int,k.split("-"))
            try:
                cut=dt(ds+"T"+sch["deadline_jst"]+":00+09:00")
                o,y,at=result(live/"results"/(k+".json"))
                if at<cut:raise ValueError("result before cutoff")
            except (OSError,ValueError,KeyError,TypeError):
                counts["result_missing_or_nonstandard"]+=1;continue
            settled.append((v,o));counts["normal_results"]+=1
            if ds<"2026-12-08":continue
            rev=cut.strftime("%H%M")
            try:
                x=read(source/"x20_predictions"/k/rev/"X20_60d_venue_frozen.json")
                check_prediction(x,k,cut,at)
                ax=set(map(int,x["exclusion24"]["fixed_pairs"][0]["lanes"]))
                if len(ax)!=2 or not ax<=set(range(1,7)):raise ValueError("bad axis")
                ps=[];limited=x.get("history_status")!="verified_prior_day"
                for m in MODELS:
                    j=read(source/"predictions"/k/rev/(m+".json"))
                    if j["model"]!=m:raise ValueError("model mismatch")
                    ps.append(check_prediction(j,k,cut,at))
                    limited|=j.get("history_status") not in ("verified_prior_day","not_required")
            except (OSError,ValueError,KeyError,TypeError):
                counts["missing_or_invalid_prediction"]+=1;continue
            counts["matched"]+=1
            q="coverage_limited" if limited else "verified";quality[q]+=1
            ids=[i for i,t in enumerate(ORD) if ax.issubset(t)]
            assert len(ids)==24
            f=sorted(ids,key=lambda i:(-national[ORD[i]]-2*local[v][ORD[i]],i))
            p=np.mean(ps,axis=0)
            joint=sorted(ids,key=lambda i:(-p[i],i))
            independent=sorted(ids,key=lambda i:(-ps[-1][i],i))
            ranks={i:24-j for j,i in enumerate(f)}
            for j,i in enumerate(joint):ranks[i]+=24-j
            fusion=sorted(ids,key=lambda i:(-ranks[i],i))
            for m,order in (("frequency",f),("joint_probability",joint),("independent_positions",independent),("fusion",fusion)):
                h=int(o in [ORD[i] for i in order[:8]])
                z=(h,h*y)
                rows[m].append(z);all_[m].append(z)
                all_[q+"_"+m].append(z)
        daily[ds]={"counts":dict(counts),"metrics":{m:metric(z) for m,z in rows.items()},"history_before":sum(national.values())}
        for v,o in settled:national[o]+=1;local[v][o]+=1
    report={"research_only":True,"evaluation_range":["2026-12-08","2026-12-11"],"daily":daily,"quality":dict(quality),"all":{m:metric(z) for m,z in all_.items()},"limitations":["Out-of-period retrospective diagnostic using saved preclose X20 axes, not the identical full_shrunk axis from the historical research. Same available normal settlements and six-model probabilities for every compared ranking. Most saved live probabilities have coverage_limited_reference status; no prospective claim or production change. Missing or nonstandard settlements and incomplete preclose predictions are explicitly counted; frequencies use only earlier dates. No real wagers; all matched payout values included."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("db","live","pred","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
