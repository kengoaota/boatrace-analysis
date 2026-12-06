"""Research-only odds-free replay. Prior-day forecasts and virtual settlement."""
import argparse,json
from collections import defaultdict,Counter,deque
from datetime import date,timedelta
from itertools import permutations
from pathlib import Path
import numpy as np
from model.archives import program,results,text,VENUES
from model.venue_research import Research,COMBOS
ORDERS=list(permutations(range(1,7),3))
GROUP=np.array([COMBOS.index(tuple(sorted(x))) for x in ORDERS])
NAMES=('global','venue','blend','recent','ensemble','fixed123')
POINTS={'original':1,'replace9':9,'include10':10,'first2_4':4}
def stat():
    return [0,0,0,0,0]
def add(s,p,h,points=1):
    s[0]+=1;s[1]+=p;s[2]+=h
    s[3]=max(s[3],s[1]-100*points*s[0])
    s[4]=max(s[4],s[3]-(s[1]-100*points*s[0]))
def fmt(s,points=1):
    n,p,h,_,dd=s
    return dict(races=n,stake=n*100*points,paid=p,hits=h,roi=round(p/(n*points),2) if n else None,profit=p-n*100*points,drawdown=dd)
def run(raw,first,last):
    state=Research()
    gc=np.ones(120);lc=np.ones((24,120))
    hist=defaultdict(deque);selected={};mtd=defaultdict(stat)
    totals=defaultdict(stat); monthly=defaultdict(stat); venues=defaultdict(stat); vm=defaultdict(stat)
    missing=[];coverage=Counter();switches=Counter();months={}
    def put(d,v,k,m,p,h):
        points=POINTS.get(m.split(':')[-1],1)
        add(totals[k,m],p,h,points);add(monthly[str(d)[:7],k,m],p,h,points)
        add(venues[v,k,m],p,h,points);add(vm[str(d)[:7],v,k,m],p,h,points)
    def multi(d,v,k,m,c,actual,payout):
        match=len(set(c)&set(actual))
        for rule,hit in [('original',match==3),('replace9',match==2),('include10',match>=2),('first2_4',set(c[:2])<=set(actual))]:
            put(d,v,k,m+':'+rule,payout if hit else 0,int(hit))
    for i in range((last-first).days+1):
        d=first+timedelta(days=i);mo=str(d)[:7]
        bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
        if not bp.exists() or not kp.exists():
            missing.append(str(d));continue
        entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
        if not entries:continue
        outcome=results(text(kp));forecast=state.predict(entries,d,details=True);Q=forecast[2]
        plan={}
        for v in sorted({v for v,r,b in entries}):
            for k in ('3f','3t'):
                key=(v,k);prev=selected.get(key)
                hh=hist[key]
                while hh and hh[0][0]<d-timedelta(days=60):hh.popleft()
                # Prior completed month + recent 28 days; candidates fixed before this replay.
                old=[x for x in hh if x[0].strftime('%Y-%m')==str(d.replace(day=1)-timedelta(days=1))[:7]]
                recent=[x for x in hh if x[0]>=d-timedelta(days=28)]
                eligible=[]
                for m in NAMES:
                    a=[x[1][m] for x in old];b=[x[1][m] for x in recent]
                    if len(a)>=30 and len(b)>=30 and sum(a)/len(a)>=100 and sum(b)/len(b)>=100:
                        # Shrink extreme historical returns; evaluate actual returns without clipping.
                        score=(sum(min(p,1000) for p in b)+30*75)/(len(b)+30)
                        eligible.append((score,m))
                cur=mtd[mo,v,k,'dynamic95']
                reset=months.get(key)!=mo
                if reset or prev is None or (cur[0]>=10 and cur[1]/cur[0]<95):
                    chosen=max((z for z in eligible if reset or z[1]!=prev),default=(0,None))[1]
                else:chosen=prev
                if chosen!=prev:switches[k]+=1
                selected[key]=chosen;months[key]=mo
                plan[key]=chosen
        pending=[];order_pending=[]
        for i,(v,r,b) in enumerate(entries):
            lanes,pay,_=outcome.get((v,r),({}, {},''))
            if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):
                coverage['excluded']+=1;continue
            q=[Q[i,0],Q[i,1],Q[i,2],Q[i,3],Q[i].mean(axis=0)]
            cond=lc[v-1]+30*gc/np.maximum(1,np.bincount(GROUP,weights=gc,minlength=20)[GROUP])
            cond=cond/np.bincount(GROUP,weights=cond,minlength=20)[GROUP]
            picks={'3f':dict(zip(NAMES,[COMBOS[int(x.argmax())] for x in q]+[(1,2,3)])),
                   '3t':dict(zip(NAMES,[ORDERS[int((x[GROUP]*cond).argmax())] for x in q]+[(1,2,3)]))}
            for k,market in [('3f','３連複'),('3t','３連単')]:
                p=pay.get(market,{})
                actual=tuple(t for t in sorted(lanes,key=lambda t:lanes[t][1])[:3])
                if k=='3f':actual=tuple(sorted(actual))
                if set(p)!={actual} or p[actual]<70:
                    coverage[k+'_excluded']+=1;continue
                coverage[k]+=1
                returns={m:p[actual] if c==actual else 0 for m,c in picks[k].items()}
                for m,paid in returns.items():
                    put(d,v,k,m,paid,int(paid>0))
                    if k=='3f':multi(d,v,k,m,picks[k][m],actual,p[actual])
                m=plan[v,k]
                if m:
                    paid=returns[m];put(d,v,k,'dynamic95',paid,int(paid>0));add(mtd[mo,v,k,'dynamic95'],paid,int(paid>0))
                    if k=='3f':multi(d,v,k,'dynamic95',picks[k][m],actual,p[actual])
                pending.append((v,k,returns))
                if k=='3t':order_pending.append((v,ORDERS.index(actual)))
        # Update only after all of the day's predictions are settled.
        for v,k,ret in pending:hist[v,k].append((d,ret))
        for v,j in order_pending:gc[j]+=1;lc[v-1,j]+=1
        state.learn(d,entries,forecast,outcome)
    return {'start':str(first),'end':str(last),'missing_days':missing,'coverage':dict(coverage),'switches':dict(switches),
            'policy':'No observed odds; daily prior-day-only learning; monthly reset; minimum 30 historical races per window; reselect on prior MTD ROI below 95 after 10 settled selections; hold when no eligible method. Fixed123 benchmark. January cold start. Exploratory historical replay, not prospective validation. Trio 9 tickets = exactly two predicted boats; 10 = at least two; 4 = first two numerically sorted predicted boats fixed. Dynamic selection is inherited from original single-ticket policy, not optimized for multi-ticket returns.',
            'overall':{k:{m:fmt(totals[k,m],POINTS.get(m.split(':')[-1],1)) for kk,m in sorted(totals) if kk==k} for k in ('3f','3t')},
            'monthly':{'|'.join(map(str,key)):fmt(s,POINTS.get(key[-1].split(':')[-1],1)) for key,s in sorted(monthly.items())},
            'venues':{'|'.join(map(str,key)):fmt(s,POINTS.get(key[-1].split(':')[-1],1)) for key,s in sorted(venues.items())},
            'venue_monthly':{'|'.join(map(str,key)):fmt(s,POINTS.get(key[-1].split(':')[-1],1)) for key,s in sorted(vm.items())}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();j=run(a.raw,a.start,a.end);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:j[k] for k in ('coverage','missing_days','overall','switches')},ensure_ascii=False))
