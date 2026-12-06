"""Independent archival research, not a reconstruction of the five live model IDs."""
import argparse, json
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from itertools import permutations
from pathlib import Path
import numpy as np
from model.archives import program, results, text
from model.venue_research import Research, COMBOS, KEYS
from scripts.replay_adaptive_portfolio import quotes

NAMES=("global","venue","blended","recent","market25","market50","prob_ev75")
MARKETS=("3f","3t")
ORDERS=[list(permutations(t)) for t in COMBOS]
def metric(x):
    n,p,h=x
    return dict(n=n,return_yen=p,hit=h,roi=p/n if n else None)
def sumrange(h,d,lo,hi=0):
    a=[x for day,x in h if d-timedelta(days=lo)<=day<d-timedelta(days=hi)]
    return [sum(x[i] for x in a) for i in range(3)]
def qualified(x,n):return x[0]>=n and x[1]>=100*x[0]
def pick_policy(hist,active,k,d):
    tr={n:sumrange(hist[k+(n,)],d,56,14) for n in NAMES}
    va={n:sumrange(hist[k+(n,)],d,14) for n in NAMES}
    old=active.get(k)
    if old and va[old][0]>=15 and va[old][1]>95*va[old][0]:return old,False
    pool=[n for n in NAMES if qualified(tr[n],30)]
    best=max(pool,key=lambda n:(tr[n][1]/tr[n][0],tr[n][0],n)) if pool else None
    return (best if best and qualified(va[best],15) else None),bool(old and va[old][0]>=15 and va[old][1]<=95*va[old][0])
def run(raw,odds,first,last,eval_start):
    research=Research();hist=defaultdict(lambda:deque(maxlen=56));active={};order=defaultdict(Counter)
    totals=defaultdict(lambda:[0,0,0]); outer=defaultdict(lambda:[0,0,0]);monthly=defaultdict(lambda:[0,0,0]); coverage=Counter();changes=Counter();errors=[]
    d=first
    while d<=last:
        bp=raw/str(d)/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
        if not bp.exists() or not kp.exists():
            errors.append(str(d));d+=timedelta(days=1);continue
        pp=program(text(bp));outcomes=results(text(kp))
        entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not entries:d+=timedelta(days=1);continue
        try:q=quotes(odds,d,text(bp))
        except (ValueError,KeyError,OSError) as e:q={};errors.append(str(d)+": odds "+str(e))
        forecast=research.predict(entries,d,details=True);Q=forecast[2];plans={};daily=defaultdict(lambda:[0,0,0]);pending=[]
        for v in range(1,25):
            for m in MARKETS:
                k=(v,m);new,trigger=pick_policy(hist,active,k,d)
                if d>=eval_start and trigger:changes["trigger95"]+=1
                if new:
                    if d>=eval_start and active.get(k)!=new:changes["adopt_or_switch"]+=1
                    plans[k]=new
        active=plans.copy()
        for i,(v,r,b) in enumerate(entries):
            lanes,pay,_=outcomes.get((v,r),({},{},''))
            p3=pay.get("３連複",{});p1=pay.get("３連単",{})
            if not (set(lanes)==set(b) and all(lanes[t][0]==b[t][0] for t in b) and
                    {x[1] for x in lanes.values() if isinstance(x[1],int)}==set(range(1,7)) and
                    len(p3)==len(p1)==1):continue
            win3,paid3=next(iter(p3.items()));win1,paid1=next(iter(p1.items()))
            if win3 not in COMBOS or tuple(sorted(win1))!=win3 or min(paid1,paid3)<70:continue
            coverage["normal_races"]+=1
            ds=dict(zip(NAMES[:4],Q[i]))
            o=q.get((v,r),{}).get("odds10")
            if o is not None:
                a=np.asarray(o);p=1/a;p/=p.sum();base=Q[i,2];ev=base*a
                ds.update(market25=.75*base+.25*p,market50=.5*base+.5*p,prob_ev75=.75*base/base.max()+.25*ev/ev.max());coverage["minute_proxy_10_races"]+=1
            # Order estimates from prior dates only; no final odds used.
            for name,p in ds.items():
                j=int(np.argmax(p));t=COMBOS[j]
                counter=order[v,t]
                pick1=max(ORDERS[j],key=lambda z:(counter[z]+1,tuple(-a for a in z)))
                for m,pick,win,paid in [("3f",t,win3,paid3),("3t",pick1,win1,paid1)]:
                    k=(v,m,name);h=int(pick==win);payout=paid*h
                    for a in (daily[k],totals[k]):a[0]+=1;a[1]+=payout;a[2]+=h
                    if d>=eval_start and plans.get((v,m))==name:
                        for a in (outer[v,m],monthly[d.strftime("%Y-%m"),m]):a[0]+=1;a[1]+=payout;a[2]+=h
            pending.append((v,win3,win1))
        # Learn only after every prediction for this date has been evaluated.
        for k,z in daily.items():hist[k].append((d,z))
        for v,t,o in pending:order[v,t][o]+=1
        research.learn(d,entries,forecast,outcomes)
        d+=timedelta(days=1)
    nextday=last+timedelta(days=1)
    rows=[]
    for v in range(1,25):
        for m in MARKETS:
            selected,_=pick_policy(hist,active,(v,m),nextday)
            rows.append(dict(venue=v,market=m,holdout=metric(outer[v,m]),next_candidate=selected,variants={n:metric(totals[v,m,n]) for n in NAMES}))
    return dict(policy="archive-venue-challenger-v1",research_only=True,first=str(first),last=str(last),eval_start=str(eval_start),coverage=dict(coverage),errors=errors,changes=dict(changes),rows=rows,monthly=[dict(month=k[0],market=k[1],**metric(v)) for k,v in sorted(monthly.items())],limitations=["Independent historical challenger; NOT the five exact live model identities.","3t uses prior venue conditional order frequencies, not reconstructed 3t odds.","Historical 10-minute labels are proxies. No closing odds as predictive input.","Outer evaluation is chronological; return target is not a guarantee."])
def selftest():
    d=date(2026,12,6);h=defaultdict(list);k=(1,"3f")
    h[k+("global",)]=[(d-timedelta(days=20),[30,3600,10]),(d-timedelta(days=1),[15,1800,5])]
    assert pick_policy(h,{},k,d)==("global",False)
    h[k+("global",)].append((d,[1000,0,0]))
    assert pick_policy(h,{},k,d)==("global",False)
    h[k+("global",)].append((d-timedelta(days=1),[15,0,0]))
    assert pick_policy(h,{k:"global"},k,d)==(None,True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--raw",type=Path,required=True);a.add_argument("--odds",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--end",type=date.fromisoformat,required=True);a=a.parse_args();selftest()
    j=run(a.raw,a.odds,date(2026,1,1),a.end,date(2026,9,1))
    a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
