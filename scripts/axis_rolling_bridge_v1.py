"""Paired diagnostics v1.0.0. No live writes. Never pool the two sources."""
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
            assert pub<=fetch<=at<cut and 600<=(cut-fetch).total_seconds()<660 and pub.date()==cut.date()
            o={z.replace("-",""):float(y) for z,y in p["odds"].items()}
            assert set(o)==set(T) and all(math.isfinite(y) and y>=1 for y in o.values())
            valid.append((fetch,pub,o))
        except (AssertionError,KeyError,TypeError,ValueError):continue
    return max(valid,key=lambda z:z[:2])[2] if valid else None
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
            if not o:coverage[d+":no_exact_10m_quote"]+=1
            rows.append(((d,v,n),q,I[actual],int(y),None if not o else np.array([o[t] for t in T])))
    return rows,dict(coverage)

import argparse,collections,json,math,re,sqlite3
from pathlib import Path
from itertools import combinations
import numpy as np
from axis_confidence_replay import MODELS,ORD,ORDER_INDEX,key,readgz

def archive(a):
    rows=readgz(a.axes);assert len(rows)==len({key(r) for r in rows})==13500
    g=np.load(a.independent,allow_pickle=False)
    ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g["keys"])}
    ps=[]
    for m in ['G_independent_positions']:
        p=g["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        ps.append(p/p.sum(1,keepdims=True))
    gp=ps[0]
    days=np.array([str(x[0]) for x in g["keys"]]);venues=np.array([int(x[1]) for x in g["keys"]]);truth=g["truth3t"].astype(int)
    wins=collections.defaultdict(set)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-09-01' AND '2026-12-05' AND market IN ('3連単','３連単') AND yen>0"):
            t="".join(re.findall("[1-6]",str(c)))
            if t in ORDER_INDEX:wins[d,int(v),int(r)].add((ORDER_INDEX[t],int(y)))
    out=[]
    for r in sorted(rows,key=key):
        k=key(r);d,v,_=k;i=ix[k];actual=truth[i]
        assert tuple(r["actual"])==tuple(ORD[actual]) and len(wins[k])==1 and next(iter(wins[k]))[0]==actual
        y=next(iter(wins[k]))[1];month=d[:7]
        out.append((k,gp[i],int(actual),y,None))
    return out,{"scope":"Prior verified 13500 unique normal payouts only. Earlier missing/refunded/unsettled counts unknown. Exhibition timestamps unverified."}

COUNT=list(range(1,13))+[18,24]
POS=(np.array(ORD)[:,:,None]==np.arange(1,7)).reshape(120,18)
F=np.column_stack([EVENT,POS]).astype(float)
JOINT=list(P12)
MASK=np.zeros((120,90))
for j,z in enumerate(JOINT):MASK[P12[z],j]=1
def evaluate(rows,split):
    rows.sort(key=lambda x:x[0])
    assert rows and len(set(r[0] for r in rows))==len(rows)
    dates=np.array([r[0][0] for r in rows])
    v=np.array([r[0][1] for r in rows])
    q=np.stack([r[1] for r in rows])
    t=np.array([r[2] for r in rows],int)
    y=np.array([r[3] for r in rows],int)
    expected=q@F
    delta=F[t]-expected
    log_adj=np.zeros_like(delta)
    freq=np.zeros_like(q)
    for day in np.unique(dates):
        mask=dates==day
        for w in (7,14,30,60,90):
            past=(dates<day)&(dates>=(dt.date.fromisoformat(day)-dt.timedelta(days=w)).isoformat())
            log_adj[mask]+=np.log1p(delta[past].sum(0)/(expected[past].sum(0)+80))/5
        for site in np.unique(v[mask]):
            local=past&(v==site)
            ix=mask&(v==site)
            log_adj[ix]+=0.5*np.log1p(delta[local].sum(0)/(expected[local].sum(0)+40))
            freq[ix]=(np.bincount(t[local],minlength=120)+1)/(local.sum()+120)
    def adjust(a):
        p=q*np.exp(a)
        return p/p.sum(1,keepdims=True)
    pair=log_adj[:,:15]@F[:,:15].T
    order=log_adj[:,15:]@F[:,15:].T
    both=adjust(pair+order)
    odds=np.stack([r[4] if r[4] is not None else np.zeros(120) for r in rows])
    later=dates>=split
    result={}
    def run(name,p,score,eligible):
        joint=(p@MASK).argmax(1)
        axes=np.array([JOINT[j][0] for j in joint])
        ex=np.array([JOINT[j][1] for j in joint])-1
        taken=np.take_along_axis(p@PRES,ex,axis=1)
        ex=np.take_along_axis(ex,taken.argsort(axis=1,kind="stable"),axis=1)
        miss=~np.take_along_axis(PRES[t],ex,axis=1)
        pair_ok=np.take_along_axis(PRES[t],axes-1,axis=1).all(1)
        brier=((p@EVENT-EVENT[t])**2).mean(1)
        for size in (12,24):
            pool=np.stack([P12[JOINT[j]] if size==12 else P24[JOINT[j][0]] for j in joint])
            rank=np.take_along_axis(pool,(-np.take_along_axis(score,pool,axis=1)).argsort(1,kind="stable"),axis=1)
            hit=(rank==t[:,None]).cumsum(1)
            def stats(m,n):
                N=int(m.sum())
                if not N:return None
                paid=y[m]*hit[m,n-1]
                cash=int(paid.sum())
                return dict(n=N,hits=int(hit[m,n-1].sum()),hit_pct=round(100*hit[m,n-1].mean(),3),roi=round(cash/N/n,3),profit=cash-N*n*100,roi_without_max=round((cash-int(paid.max()))/N/n,3))
            data={}
            for key,m in [('early',~later),('later',later),('all',np.ones(len(rows),bool))]:
                m=m&eligible
                if not m.any():continue
                data[key]={str(n):stats(m,n) for n in COUNT if n<=size}
                data[key]['diagnostics']=[round(float(a[m].mean()),6) for a in (pair_ok,miss[:,0],miss[:,1],miss.all(1),brier)]
            m=later&eligible
            data['later2_venue']={str(i):stats(m&(v==i),2) for i in range(1,25)}
            data['later2_day']={i:stats(m&(dates==i),2) for i in np.unique(dates[m])}
            result[name+str(size)]=data
    for name,p in [('joint',q),('pair',adjust(pair)),('position',adjust(order)),('both',both),('blend',.85*both+.15*freq)]:
        run(name,p,p,v>0)
    run('frequency',both,freq,v>0)
    if odds.any():
        for name,score in [('quoteProb',both),('quoteEV',both*odds),('quoteMix',both*np.sqrt(odds))]:
            run(name,both,score,odds[:,0]>0)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    assert list(T)==[''.join(map(str,o)) for o in ORD]
    report=dict(version='1.0.0',sha=os.environ['GITHUB_SHA'],research_only=True,
        diagnostics=['axis_hit','exclude1','exclude2','exclude_both','mean_15_pair_brier'],
        rules='100 yen each. Fixed hypotheses. Prior days within each cohort only, rolling shrinkage. Joint mass over 90 configurations. Odds subset fetch 600 to <660 seconds before cutoff and no later than calculation. No prospective claim. Historical G and saved X20 replay separate. Previously inspected periods. No promotion.')
    for name,fn,split in [('G',archive,'2026-10-01'),('X20',saved,'2026-12-12')]:
        rows,coverage=fn(a)
        report[name]=dict(coverage=coverage,split=split,models=evaluate(rows,split))
        print(name,len(rows))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
