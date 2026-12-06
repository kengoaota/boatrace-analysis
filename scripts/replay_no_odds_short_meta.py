"""Research-only short-window meta-model. No quoted odds, no wagering."""
import argparse,json,gzip
from collections import Counter,defaultdict
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from model.archives import program,results,text
from model.venue_research import Research,COMBOS
from scripts.replay_no_odds_venue import ORDERS,GROUP,NAMES,stat,add,fmt
START=date(2026,1,1)
EVAL=date(2026,10,1)
WARM=date(2026,7,1)
RULES=('weekly_all','weekly_top1','weekly_top3','daily_top1','daily_top3','daily_threshold90','daily_threshold100')
def ledger(raw,first,last,return_model=False):
    n=(last-first).days+1
    # date, venue, market, method, (count, payout, hit, clipped payout)
    a=np.zeros((n,24,2,len(NAMES),4),dtype=np.int64)
    active=np.zeros((n,24),bool)
    races=defaultdict(list);missing=[];coverage=Counter()
    state=Research();gc=np.ones(120);lc=np.ones((24,120))
    for i in range(n):
        d=first+timedelta(days=i)
        bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
        if not bp.exists() or not kp.exists():missing.append(str(d));continue
        entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
        if not entries:continue
        forecast=state.predict(entries,d,details=True);Q=forecast[2]
        # Compute all candidate picks before looking at this day's results.
        forecasts=[]
        for t,(v,r,b) in enumerate(entries):
            active[i,v-1]=True
            q=[Q[t,0],Q[t,1],Q[t,2],Q[t,3],Q[t].mean(axis=0)]
            cond=lc[v-1]+30*gc/np.bincount(GROUP,weights=gc,minlength=20)[GROUP]
            cond=cond/np.bincount(GROUP,weights=cond,minlength=20)[GROUP]
            forecasts.append(([COMBOS[int(x.argmax())] for x in q]+[(1,2,3)],
                              [ORDERS[int((x[GROUP]*cond).argmax())] for x in q]+[(1,2,3)]))
        outcome=results(text(kp));pending=[]
        for (v,r,b),picks in zip(entries,forecasts):
            lanes,pay,_=outcome.get((v,r),({}, {},''))
            if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):
                coverage['excluded']+=1;continue
            order=tuple(t for t in sorted(lanes,key=lambda t:lanes[t][1])[:3])
            for k,market in enumerate(('３連複','３連単')):
                actual=tuple(sorted(order)) if k==0 else order;p=pay.get(market,{})
                if set(p)!={actual} or p[actual]<70:coverage[str(k)+'_excluded']+=1;continue
                ret=np.array([p[actual] if c==actual else 0 for c in picks[k]],dtype=np.int64)
                a[i,v-1,k,:,0]+=1;a[i,v-1,k,:,1]+=ret;a[i,v-1,k,:,2]+=(ret>0)
                a[i,v-1,k,:,3]+=np.minimum(ret,1000 if k==0 else 5000)
                races[i,v-1,k].append(ret)
                coverage['3f' if k==0 else '3t']+=1
                if k==1:pending.append((v,ORDERS.index(order)))
        for v,j in pending:gc[j]+=1;lc[v-1,j]+=1
        state.learn(d,entries,forecast,outcome)
    return (a,active,races,missing,dict(coverage),state,gc,lc) if return_model else (a,active,races,missing,dict(coverage))
def features(c,t,v,k,m):
    if t<56:return None
    x=[]
    for w in (7,14,28,56):
        n,p,h,clip=c[t,v,k,m]-c[t-w,v,k,m]
        if w==28 and n<20:return None
        # shrink sparse groups toward 75%; use actual and clipped past payouts separately
        x.extend((((p+20*75)/(n+20)-80)/50,((clip+20*75)/(n+20)-80)/50,
                  h/(n+10),np.log1p(n)/5))
    n0,p0,_,_=c[t-7,v,k,m]-c[t-14,v,k,m]
    n1,p1,_,_=c[t,v,k,m]-c[t-7,v,k,m]
    x.append(((p1+750)/(n1+10)-(p0+750)/(n0+10))/50)
    n,p,h,clip=c[t,v,k,m]
    x.extend(((p+50*75)/(n+50)-80)/50 for p in (p,clip))
    return np.array([1,*x,*[float(j==v) for j in range(24)],*[float(j==m) for j in range(len(NAMES))]])
def fit(c,t,k):
    xs=[];ys=[]
    # Nonoverlapping completed seven-day outcomes. End <= forecast day.
    for j in range(56,t-6,7):
        for v in range(24):
            for m in range(len(NAMES)):
                x=features(c,j,v,k,m);n,p,h,clip=c[j+7,v,k,m]-c[j,v,k,m]
                if x is None or n<12:continue
                xs.append(x);ys.append(min(150,p/n))
    if len(xs)<100:return None
    X=np.stack(xs);Y=np.array(ys);pen=np.eye(X.shape[1])*80;pen[0,0]=0
    return np.linalg.solve(X.T@X+pen,X.T@Y)
def summary(s):
    z=fmt(s[:5]);z['max_payout']=s[5];z['roi_without_largest_payout']=round((s[1]-s[5])/s[0],2) if s[0] else None
    return z
def cell():return stat()+[0]
def accum(s,p):add(s,p,int(p>0));s[5]=max(s[5],p)
def run(raw,first,last):
    a,active,races,missing,coverage=ledger(raw,first,last)
    c=np.concatenate([np.zeros_like(a[:1]),a.cumsum(axis=0)])
    stats=defaultdict(cell);monthly=defaultdict(cell);venue=defaultdict(cell)
    mtd=defaultdict(cell);changes=Counter();prev={};daily=[];beta={};weekly={}
    for t in range(len(a)):
        d=first+timedelta(days=t);mo=str(d)[:7]
        if d<WARM:continue
        week=t-t%7
        for k in range(2):
            if (week,k) not in beta:
                b=fit(c,week,k);beta[week,k]=b
                if b is not None:
                    weekly[week,k]=scores(c,week,k,b)
            b=beta[week,k]
            if b is None:continue
            day=scores(c,t,k,b)
            for rule in RULES:
                current=weekly[week,k] if rule.startswith('weekly') else day
                # Venue activity comes from program only, not actual settled count.
                eligible=[]
                for v,opts in current.items():
                    if not active[t,v]:continue
                    # For daily rules, avoid a method with >=10 previously settled selections
                    # and <95% month-to-date ROI; evaluate next ranked alternative.
                    opts=[(s,m) for s,m in opts if not rule.startswith('daily') or
                          mtd[mo,k,rule,v,m][0]<10 or mtd[mo,k,rule,v,m][1]/mtd[mo,k,rule,v,m][0]>=95]
                    if opts:eligible.append((opts[0][0],v,opts[0][1]))
                eligible.sort(key=lambda z:(-z[0],z[1],z[2]))
                if rule.endswith('top1'):eligible=eligible[:1]
                elif rule.endswith('top3'):eligible=eligible[:3]
                elif 'threshold' in rule:eligible=[z for z in eligible if z[0]>=int(rule[-2:] if rule.endswith('90') else '100')]
                # Choices for entire day fixed before settlement.
                period='evaluation' if d>=EVAL else 'development'
                for score,v,m in eligible:
                    key=k,rule,v
                    if prev.get(key)!=m:changes[str(k),rule]+=1
                    prev[key]=m
                    daily.append([str(d),v+1,'3f' if k==0 else '3t',rule,NAMES[m],round(score,2)])
                    for arr in races.get((t,v,k),[]):
                        p=int(arr[m])
                        for s in (stats[k,rule,period],stats[k,rule,'all'],monthly[k,rule,mo],venue[k,rule,v+1,period],mtd[mo,k,rule,v,m]):accum(s,p)
    def market(k):return '3f' if k==0 else '3t'
    result={market(k):{rule:{p:summary(stats[k,rule,p]) for p in ('development','evaluation','all')} for rule in RULES} for k in range(2)}
    return {'start':str(first),'end':str(last),'evaluation_from':str(EVAL),'missing_days':missing,'coverage':coverage,
            'policy':'7/14/28/56-day pre-day features; weekly ridge fit on completed 7-day targets only; six base methods; clipped training target, raw settlement; daily alternatives screened by prior MTD method return. Research only, retrospective evaluation, not prospective validation. No odds. No method or threshold selected from evaluation.',
            'results':result,'monthly':{'|'.join(map(str,key)):summary(s) for key,s in sorted(monthly.items())},
            'venue_period':{'|'.join(map(str,key)):summary(s) for key,s in sorted(venue.items())},
            'changes':{'|'.join(key):v for key,v in changes.items()},'daily_research_choices':daily}
def scores(c,t,k,b):
    out={}
    for v in range(24):
        z=[]
        for m in range(len(NAMES)):
            x=features(c,t,v,k,m)
            if x is not None:z.append((float(x@b),m))
        if z:out[v]=sorted(z,key=lambda x:(-x[0],x[1]))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--start',type=date.fromisoformat,default=START);p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();j=run(args.raw,args.start,args.end);choices=j.pop('daily_research_choices');args.output.with_name('no_odds_short_meta_choices.json.gz').write_bytes(gzip.compress(json.dumps(choices,ensure_ascii=False,separators=(',',':')).encode(),mtime=0));args.output.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps({k:j[k] for k in ('coverage','missing_days','results')},ensure_ascii=False))
