"""Odds-free segmented replay; separate research output, no live decisions."""
import argparse,json
from collections import defaultdict,deque,Counter
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from model.archives import program,results,text
from model.venue_research import Research,COMBOS
from scripts.replay_no_odds_venue import ORDERS,GROUP,NAMES,stat,add,fmt
FAMILIES=('half','ability','motor_local','half_ability')
VARIANTS=[(f,w,g) for f in FAMILIES for w in (7,14,28) for g in (95,100)]
SPLIT=date(2026,10,1)
def groups(r,b):
    half='early' if r<=6 else 'late'
    n=np.array([b[t][2] for t in range(1,7)])
    l=np.array([b[t][3] or b[t][2] for t in range(1,7)])
    m=np.array([b[t][4] for t in range(1,7)])
    gap=n[0]-max(n[1:])
    ability='inside_strong' if gap>=.5 else 'inside_weak' if gap<=-.5 else 'close'
    # Cross-sectional motor/local ranking alignment, no outcome information.
    a=l-l.mean();z=m-m.mean()
    corr=float(a@z/(np.linalg.norm(a)*np.linalg.norm(z))) if np.linalg.norm(a)*np.linalg.norm(z)>0 else 0
    ml='positive' if corr>=.3 else 'negative' if corr<=-.3 else 'mixed'
    return dict(half=half,ability=ability,motor_local=ml,half_ability=half+':'+ability)
def summary(s):
    a=fmt(s[:5]);a['max_payout']=s[5];a['roi_without_largest_payout']=round((s[1]-s[5])/s[0],2) if s[0] else None
    return a
def cell():return stat()+[0]
def accumulate(s,p):
    add(s,p,int(p>0));s[5]=max(s[5],p)
def run(raw,first,last):
    state=Research();gc=np.ones(120);lc=np.ones((24,120))
    history=defaultdict(deque);mtd=defaultdict(cell);last_choice={};changes=Counter()
    metrics=defaultdict(cell);monthly=defaultdict(cell);venues=defaultdict(cell)
    missing=[];coverage=Counter()
    for i in range((last-first).days+1):
        d=first+timedelta(days=i);mo=str(d)[:7]
        bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
        if not bp.exists() or not kp.exists():
            missing.append(str(d));continue
        entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
        if not entries:continue
        forecast=state.predict(entries,d,details=True);Q=forecast[2];outcome=results(text(kp))
        grouped=[groups(r,b) for v,r,b in entries];daily={};plan={}
        # Freeze every choice for the day before any settlement.
        for v,k,f,gp in sorted({(v,k,f,gp) for (v,r,b),gs in zip(entries,grouped) for f,gp in gs.items() for k in ('3f','3t')}):
            key=(v,k,f,gp);hh=history[key]
            while hh and hh[0][0]<d-timedelta(days=28):hh.popleft()
            for w in (7,14,28):
                rows=[x for x in hh if x[0]>=d-timedelta(days=w)]
                n=sum(x[1] for x in rows)
                if n<max(20,w):continue
                paid=np.sum([x[2] for x in rows],axis=0);peak=np.max([x[3] for x in rows],axis=0)
                robust=(paid-peak)/n
                for g in (95,100):
                    vid=f'{f}:{w}:{g}';pk=(vid,v,k,gp)
                    prev=last_choice.get(pk)
                    options=[]
                    for m in range(len(NAMES)):
                        if robust[m]<g:continue
                        s=mtd[mo,pk,m]
                        if s[0]>=10 and s[1]/s[0]<95:continue
                        options.append(((paid[m]-peak[m]+30*75)/(n+30),-m,m))
                    if prev is not None and any(x[2]==prev for x in options):
                        # Keep current method until no longer eligible.
                        choice=prev
                    else:choice=max(options)[2] if options else None
                    if choice!=prev:changes[vid,k]+=1
                    last_choice[pk]=choice
                    if choice is not None:plan[pk]=choice
        order_pending=[]
        for idx,(v,r,b) in enumerate(entries):
            lanes,pay,_=outcome.get((v,r),({}, {},''))
            if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):
                coverage['excluded']+=1;continue
            q=[Q[idx,0],Q[idx,1],Q[idx,2],Q[idx,3],Q[idx].mean(axis=0)]
            cond=lc[v-1]+30*gc/np.bincount(GROUP,weights=gc,minlength=20)[GROUP]
            cond=cond/np.bincount(GROUP,weights=cond,minlength=20)[GROUP]
            picks={'3f':[COMBOS[int(x.argmax())] for x in q]+[(1,2,3)],
                   '3t':[ORDERS[int((x[GROUP]*cond).argmax())] for x in q]+[(1,2,3)]}
            for k,market in [('3f','３連複'),('3t','３連単')]:
                actual=tuple(t for t in sorted(lanes,key=lambda t:lanes[t][1])[:3])
                if k=='3f':actual=tuple(sorted(actual))
                p=pay.get(market,{})
                if set(p)!={actual} or p[actual]<70:coverage[k+'_excluded']+=1;continue
                coverage[k]+=1
                ret=np.array([p[actual] if c==actual else 0 for c in picks[k]],dtype=int)
                for f,gp in grouped[idx].items():
                    hk=(v,k,f,gp)
                    if hk not in daily:daily[hk]=[0,np.zeros(len(NAMES),int),np.zeros(len(NAMES),int)]
                    z=daily[hk];z[0]+=1;z[1]+=ret;z[2]=np.maximum(z[2],ret)
                    for w in (7,14,28):
                        for g in (95,100):
                            vid=f'{f}:{w}:{g}';pk=(vid,v,k,gp);m=plan.get(pk)
                            if m is None:continue
                            paid=int(ret[m]);period='development' if d<SPLIT else 'evaluation'
                            accumulate(metrics[k,vid,period],paid)
                            accumulate(metrics[k,vid,'all'],paid)
                            accumulate(monthly[k,vid,mo],paid)
                            accumulate(venues[k,vid,v,period],paid)
                            accumulate(mtd[mo,pk,m],paid)
                if k=='3t':order_pending.append((v,ORDERS.index(actual)))
        for key,z in daily.items():history[key].append((d,*z))
        for v,j in order_pending:gc[j]+=1;lc[v-1,j]+=1
        state.learn(d,entries,forecast,outcome)
    variants={};chosen={}
    for k in ('3f','3t'):
        opts=[]
        for f,w,g in VARIANTS:
            vid=f'{f}:{w}:{g}';a={p:summary(metrics[k,vid,p]) for p in ('development','evaluation','all')}
            variants[k+'|'+vid]=a
            s=a['development']
            if s['races']>=200:opts.append((s['roi_without_largest_payout'],vid))
        if opts:
            vid=max(opts)[1];chosen[k]={'variant':vid,**variants[k+'|'+vid]}
    return {'start':str(first),'end':str(last),'split':str(SPLIT),'missing_days':missing,'coverage':dict(coverage),
            'policy':'24 predeclared segment/window/robust-threshold variants per market; no odds; prior-day only. Minimum max(20,window) observations. Historical max payout subtracted with stake retained. Prior month-to-date per method stop below 95 after 10 selections. Development choice by robust ROI with >=200 selections; October onward replay evaluation is chronological but historical, not untouched prospective validation.',
            'chosen_development_only':chosen,'variants':variants,
            'monthly':{'|'.join(map(str,key)):summary(s) for key,s in sorted(monthly.items())},
            'venue_period':{'|'.join(map(str,key)):summary(s) for key,s in sorted(venues.items())},
            'switches':{'|'.join(key):v for key,v in changes.items()}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();j=run(a.raw,a.start,a.end);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:j[k] for k in ('coverage','missing_days','chosen_development_only')},ensure_ascii=False))
