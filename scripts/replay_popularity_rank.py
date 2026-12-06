"""Descriptive market-rank backtest; no production changes.
Use official settled results, keep observed timestamps and untimed snapshots separate.
"""
import argparse,json
from collections import defaultdict,Counter,deque
from datetime import timedelta
from pathlib import Path
import numpy as np
from scripts.replay_venue_v4 import Research,program,results,text,COMBOS,ORDER,GROUP,START,END,EXCLUDE,prior_weights
from scripts.replay_untimed_odds import snapshots,SOURCE_COMMIT
from scripts.replay_three_models import archive_pair,cutoff_map,live_inputs

def stats():
    return [0,0,0,0.,0,0]
def add(z,hit,pay,odds):
    ret=int(pay) if hit else 0
    z[0]+=1;z[1]+=int(hit);z[2]+=ret;z[3]+=float(odds)
    z[4]=max(z[4],ret);z[5]+=int(ret==0)
def output(z):
    n,h,p,o,m,_=z
    return dict(n=n,hits=h,hit_percent=100*h/n,stake=100*n,paid=p,profit=p-100*n,
                roi=p/n,mean_odds=o/n,roi_without_largest=(p-m)/n)
def rank_odds(a):
    # Same odds: use stable combination ordering, not result or future information.
    return np.argsort(a,kind="stable")
def band(x):
    return next((f"under_{v}" for v in (2,3,5,10,15,30,50,100,300) if x<v),"300_plus")
def main(a):
    totals=defaultdict(stats);cross=defaultdict(stats);bands=defaultdict(stats);ties=Counter();coverage=Counter()
    state=Research();hist=defaultdict(deque);freq=np.zeros((24,120));global_freq=np.zeros(120)
    missing=[]
    for di in range((END-START).days+1):
        d=START+timedelta(days=di);bp=a.raw/str(d)/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
        if not bp.is_file() or not kp.is_file():missing.append(str(d));continue
        src=text(bp);pp=program(src);out=results(text(kp))
        ee=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not ee:continue
        f=state.predict(ee,d,details=True);Q=f[2]
        untimed=snapshots(a.odds,d) if d not in EXCLUDE else {}
        timed=archive_pair(a.public,d,cutoff_map(src)) if d not in EXCLUDE else {}
        if d not in EXCLUDE:
            _,lp,_=live_inputs(a.live,d);timed.update(lp)
        weights={(v,k):prior_weights(hist[v,k],d) for v in range(1,25) for k in ("3f","3t")}
        loss=defaultdict(lambda:np.zeros(5));count=Counter();pending=[]
        for i,(v,r,b) in enumerate(ee):
            lanes,pay,_=out.get((v,r),({}, {},''))
            if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values() if isinstance(x[1],int)}!=set(range(1,7)):continue
            p3=pay.get("３連複",{});pt=pay.get("３連単",{})
            if len(p3)!=1 or len(pt)!=1:continue
            c3=next(iter(p3));ct=next(iter(pt))
            if c3 not in COMBOS or ct not in ORDER or tuple(sorted(ct))!=c3 or min(next(iter(p3.values())),next(iter(pt.values())))<70:continue
            ys={"3f":COMBOS.index(c3),"3t":ORDER.index(ct)};payouts={"3f":next(iter(p3.values())),"3t":next(iter(pt.values()))}
            base=Q[i];q3=np.stack([*base,base.mean(0)])
            g=global_freq+10;local=freq[v-1]+30*g/np.bincount(GROUP,weights=g,minlength=20)[GROUP]
            conditional=local/np.bincount(GROUP,weights=local,minlength=20)[GROUP]
            qs={"3f":q3,"3t":q3[:,GROUP]*conditional}
            ai={}
            for k,z in qs.items():
                y=ys[k];loss[v,k]-=np.log(np.maximum(z[:,y],1e-12));count[v,k]+=1
                ai[k]=weights[v,k]@z
            pending.append((v,ys["3t"]));coverage["normal_settled"]+=1
            for ds,snap in (("untimed_reference",untimed.get((v,r))),("verified_9_12min",timed.get((v,r)))):
                if snap is None:continue
                coverage[ds]+=1
                for k,o in zip(("3f","3t"),snap[:2]):
                    y=ys[k];p=payouts[k];order=rank_odds(o)
                    inverse=np.empty(len(order),int);inverse[order]=np.arange(1,len(order)+1)
                    if len(set(o))<len(o):ties[ds,k]+=1
                    scopes=("all","venue:"+str(v),"month:"+str(d)[:7],"half:"+("1-6" if r<=6 else "7-12"))
                    for rank,j in enumerate(order,1):
                        for scope in scopes:add(totals[ds,k,scope,rank],j==y,p,o[j])
                        if rank<=20:
                            add(bands[ds,k,"all",rank,band(o[j])],j==y,p,o[j])
                    ai_order=np.argsort(-ai[k],kind="stable")
                    for rank,j in enumerate(ai_order[:3],1):
                        market_rank=int(inverse[j])
                        for scope in ("all","venue:"+str(v)):
                            add(cross[ds,k,scope,rank,market_rank],j==y,p,o[j])
        for key,n in count.items():
            hist[key].append((d,n,loss[key]))
            while hist[key] and hist[key][0][0]<d-timedelta(days=56):hist[key].popleft()
        for v,y in pending:freq[v-1,y]+=1;global_freq[y]+=1
        state.learn(d,ee,f,out)
        if di%30==0:print(str(d),dict(coverage),flush=True)
    report={"period":[str(START),str(END)],"source_commit":SOURCE_COMMIT,"coverage":dict(coverage),
            "excluded_odds_dates":sorted(map(str,EXCLUDE)),"missing_official_days":missing,
            "tie_races":{"|".join(k):v for k,v in ties.items()},
            "policy":["Historical descriptive flat 100-yen accounting for every rank; no selection fitted on results.",
                      "Untimed observations may be after cutoff; separate from verified 9-12 minute observations relative to scheduled cutoff.",
                      "Stable combination index breaks tied odds. Not necessarily official popularity labels.",
                      "AI probability ranks use prior-day V4 model only, with same-day settlement deferred.",
                      "Odds bands are conditional descriptive subgroups; no independent prospective proof.",
                      "No 20-to-8 minute rank-change study in this run."],
            "rank":{},"ai_cross":{},"odds_band":{}}
    for (ds,k,scope,r),z in totals.items():
        report["rank"].setdefault(ds,{}).setdefault(k,{}).setdefault(scope,{})[str(r)]=output(z)
    for (ds,k,scope,ai,mr),z in cross.items():
        report["ai_cross"].setdefault(ds,{}).setdefault(k,{}).setdefault(scope,{})[f"{ai}:{mr}"]=output(z)
    for (ds,k,scope,r,b),z in bands.items():
        report["odds_band"].setdefault(ds,{}).setdefault(k,{}).setdefault(scope,{})[f"{r}:{b}"]=output(z)
    a.output.write_text(json.dumps(report,ensure_ascii=False,separators=(",",":"))+"\n")
    print(json.dumps({"coverage":report["coverage"],"first_three":{ds:{k:{r:z for r,z in v["all"].items() if int(r)<=3} for k,v in data.items()} for ds,data in report["rank"].items()}},ensure_ascii=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","odds","public","live","output"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
