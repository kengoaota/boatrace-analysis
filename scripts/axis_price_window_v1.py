"""Paired diagnostics v1.1.0. No live writes. Never pool the two sources."""
import os, datetime as dt
from axis_historical_small_counts import P12,P24,PAIRS
from axis_confidence_replay import EVENT,PRES
import argparse,collections,json,math
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np
from saved_axis_v2_audit import ORD,T,I,S,P,AX,EX,stamp,payout,norm,metric,read

def quotes(root,k,cut,at):
    valid=[]
    for f in (root/"timed"/k).glob(cut.strftime("%H%M")+"-*.json"):
        try:
            x=read(f);p=x["pages"]["odds3t"]
            assert p["status"]=="saved" and p["matrix_complete"] is True
            assert stamp(x["deadline"])==stamp(p["deadline"])==cut
            u=urlparse(p["source"]);qs=parse_qs(u.query);v,n=map(int,k.split("-"))
            assert u.hostname=="www.boatrace.jp" and u.path.endswith("/odds3t") and qs["hd"]==[cut.strftime("%Y%m%d")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n
            fetch,pub=stamp(p["fetched_at"]),stamp(p["publisher_at"])
            assert pub<=fetch<cut and at<=fetch and 540<=(cut-fetch).total_seconds()<660 and pub.date()==cut.date()
            o={z.replace("-",""):float(y) for z,y in p["odds"].items()}
            assert set(o)==set(T) and all(math.isfinite(y) and y>=1 for y in o.values())
            valid.append((fetch,pub,o))
        except (AssertionError,KeyError,TypeError,ValueError):continue
    return min(valid,key=lambda z:abs((cut-z[0]).total_seconds()-600)) if valid else None
def saved(a):
    groups=collections.defaultdict(list);coverage=collections.Counter();rows=[]
    for folder in sorted(a.pred.glob("2026-12-*")):
        d=folder.name
        if not "2026-12-08"<=d<="2026-12-13":continue
        if not (folder/"x20_latest.json").is_file():
            coverage[d+":missing_x20_index"]+=1
            continue
        latest=read(folder/"x20_latest.json");assert latest["date"]==d
        for x in latest["races"]:
            if x.get("status")!="saved":continue
            coverage[d+":saved"]+=1;k=x["key"]
            try:
                cut=stamp(x["cutoff"]);at=stamp(x["calculated_at"])
                p=read(folder/"x20_predictions"/k/cut.strftime("%H%M")/"X20_60d_venue_frozen.json")
                assert cut.date().isoformat()==d and p["key"]==k and p["cutoff"]==x["cutoff"] and stamp(p["calculated_at"])==at<cut and p["status"]=="saved" and p["virtual_only"]
                q=np.asarray(p["probabilities"],float)
                assert q.shape==(120,) and np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6 and T[q.argmax()]==p["trifecta"].replace("-","")
                raw=read(a.live/"live"/d/"results"/(k+".json"))
                v,n=map(int,k.split("-"));u=urlparse(raw["source"]);qs=parse_qs(u.query)
                assert u.hostname=="www.boatrace.jp" and qs["hd"]==[d.replace("-","")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n and int(raw["venue"])==v and int(raw["race"])==n and raw["status"]=="confirmed" and cut<=stamp(raw["fetched_at"])
                if any(tab and tab[0] and norm(tab[0][0])=="返還" and any(norm(cell) for row in tab[1:] for cell in row) for tab in raw["tables"]):
                    coverage[d+":refund"]+=1;continue
                actual,y,_=payout(raw);actual="".join(map(str,actual))
            except (AssertionError,KeyError,ValueError,TypeError,FileNotFoundError) as exc:
                coverage[d+":"+type(exc).__name__]+=1;continue
            coverage[d+":matched"]+=1
            o=quotes(a.live/"live"/d,k,cut,at)
            if not o:coverage[d+":no_eligible_quote"]+=1;continue
            rows.append(((d,v,n),q,I[actual],int(y),np.array([o[2][t] for t in T]),int((cut-o[0]).total_seconds())))
    return rows,dict(coverage)


from axis_rolling_bridge_v1 import MASK, JOINT, COUNT, P12, P24
def compare(rows):
    if not rows:return {}
    assert len({x[0] for x in rows})==len(rows)
    q=np.stack([x[1] for x in rows])
    odds=np.stack([x[4] for x in rows])
    truth=np.array([x[2] for x in rows])
    yen=np.array([x[3] for x in rows])
    dates=np.array([x[0][0] for x in rows])
    lead=np.array([x[5] for x in rows])
    choice=[JOINT[j] for j in (q@MASK).argmax(1)]
    out={}
    for size in (12,24):
        pool=np.stack([P12[z] if size==12 else P24[z[0]] for z in choice])
        for name,score in [('prob',q),('EV',q*odds),('mix',q*np.sqrt(odds))]:
            rank=np.take_along_axis(pool,(-np.take_along_axis(score,pool,axis=1)).argsort(1,kind='stable'),axis=1)
            hits=(rank==truth[:,None]).cumsum(1)
            group={}
            for period,mask in [('all',lead>0),('early',dates<'2026-12-12'),('later',dates>='2026-12-12'),('strict10',lead>=600),('fallback9',lead<600)]:
                N=int(mask.sum())
                if not N:continue
                group[period]={}
                for n in COUNT:
                    if n>size:continue
                    h=hits[mask,n-1]
                    cash=yen[mask]*h
                    group[period][n]=dict(n=N,hits=int(h.sum()),hit_pct=round(h.mean()*100,3),roi=round(cash.mean()/n,3),profit=int(cash.sum())-N*n*100,roi_without_max=round((cash.sum()-cash.max())/N/n,3))
            out[name+str(size)]=group
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('pred','live','out'):parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    rows,coverage=saved(a)
    report=dict(version='1.1.0',sha=os.environ['GITHUB_SHA'],research_only=True,coverage=coverage,
        rules='Separate decision at T-9. X20 calculated by quote fetch. Closest available fetch to T-10 within [540,660) seconds before close. Strict10 subset [600,660). Forecast unchanged. Re-ranked virtual sets only. Normal uniquely settled races. No promotion.',
        models=compare(rows))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(len(rows))
