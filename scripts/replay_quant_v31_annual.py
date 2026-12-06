"""Annual historical proxy of V3.1 promotion logic; not exact live V3.1.
Uses daily prior-only Research coefficients and complete 3f historical quotes.
No historical 3t imputation, no live or production decisions.
"""
import argparse, json, math, sys
from collections import defaultdict, Counter
from datetime import date,timedelta
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'generations/v3.0-weekly-live-20261205'))
import autolearn as a
from model.archives import program,results,text,validate
from model.venue_research import Research,COMBOS,KEYS,archive_quotes
from model.quant_portfolio import Quant

def selection(probs,od):
    out={}
    for k in a.RULES:
        name,cap,ev=k.split(':')
        q=probs[name]; e=q*od
        valid=(od>=1.1)&(od<=float(cap))&(q>=.06)
        j=int(np.argmax(np.where(valid,e,-1)))
        out[k]={'combination':KEYS[j]} if valid[j] and e[j]>=float(ev) else None
    return out

def metrics(rows):
    n=len(rows);hits=sum(x[0] for x in rows);paid=sum(x[1] for x in rows)
    return dict(bets=n,hits=hits,hit_rate=100*hits/n if n else None,
                stake=100*n,return_yen=paid,profit=paid-100*n,
                roi=paid/n if n else None,trimmed_roi=(paid-max((x[1] for x in rows),default=0))/n if n else None)
def account(row,rule):
    c=row['candidates'].get(rule)
    if c is None:return None
    hit=int(c['combination']==row['winner'])
    return (hit,hit*row['payout'])
def run(raw,odds,strict):
    state=Research();quant=Quant();plan=None;past=[];weeks={}
    groups=defaultdict(list);coverage={};events=[];counts=Counter()
    start=date(2026,1,1);end=date(2026,12,5);day=start
    def add(mode,v,d,value):
        if value is None:return
        for key in ((mode,'all','all'),(mode,str(v),'all'),(mode,'all',str(d)[:7]),(mode,str(v),str(d)[:7])):
            groups[key].append(value)
    while day<=end:
        prev=day;day+=timedelta(days=1);d=prev
        past=[r for r in past if date.fromisoformat(r['date'])>=d-timedelta(days=46)]
        plan=a.build(past,d,plan)
        for v,p in plan['venues'].items():
            if p['decision']!='retain':
                events.append(dict(date=str(d),venue=v,decision=p['decision'],active=p['active_rule'],pending=p['pending'],evaluation=p['evaluation']))
        if not weeks or (d-start).days%7==0:
            weeks={}
            for v in range(1,25):
                rows=[r for r in past if r['venue']==v and date.fromisoformat(r['date'])>=d-timedelta(days=28)]
                scores=[(a.rank(a.stats(rows,k)),k) for k in a.RULES]
                score,k=max(scores)
                weeks[v]=k if score>=100 else None
        bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
        cov=dict(archive=False,normal=0,odds=0);coverage[str(d)]=cov
        if not bp.exists() or not kp.exists():
            cov['reason']='missing B/K';continue
        source=text(bp);pp=program(source);rr=results(text(kp))
        entries=[(v,r,{i:(b[0],*b[2:]) for i,b in boats.items()}) for (v,r),boats in sorted(pp.items()) if set(boats)==set(range(1,7))]
        if not entries:cov['reason']='no complete entries';continue
        cov['archive']=True;cov['entries']=len(entries)
        qo=archive_quotes(odds,d,source)
        f=state.predict(entries,d,details=True);Q=f[2];quant.begin(d)
        for i,(v,r,b) in enumerate(entries):
            lanes,pay,_=rr.get((v,r),({}, {},''))
            if validate(pp[v,r],lanes,pay)!='分析対象':continue
            win,payout=next(iter(pay['３連複'].items()));y=COMBOS.index(win);cov['normal']+=1
            hit=int(Q[i,0].argmax()==y);add('entry_only_top1',v,d,(hit,hit*payout))
            quote=qo.get((v,r),{}).get('8asof')
            if quote is None:continue
            od=np.asarray([quote[k] for k in KEYS]);market=1/od;market/=market.sum()
            _,experts=quant.forecast(v,base=Q[i,0],venue=Q[i,1],recent=Q[i,3],odds10=od)
            names=list(experts);w=quant.weights(v,names);shrink=sum(x*experts[k] for x,k in zip(w,names))
            probs={'base':Q[i,0],'global':.5*Q[i,0]+.5*market,'venue_shrink':shrink}
            c=selection(probs,od);row=dict(date=str(d),venue=v,race=r,candidates=c,winner=KEYS[y],payout=payout)
            cov['odds']+=1
            add('fixed_proxy',v,d,account(row,a.BASE))
            add('weekly_proxy',v,d,account(row,weeks[v]))
            add('autolearn_proxy',v,d,account(row,plan['venues'][str(v)]['active_rule']))
            past.append(row);quant.record(v,experts,y)
        state.learn(d,entries,f,rr);quant.settle()
        # Do not update rule selectors until the next day's plan.
        if d.day==1 or d==end:print(d,cov,flush=True)
    modes=('entry_only_top1','fixed_proxy','weekly_proxy','autolearn_proxy')
    monthly={str(date(2026,m,1))[:7]:{mode:metrics(groups[mode,'all',str(date(2026,m,1))[:7]]) for mode in modes} for m in range(1,13)}
    venue={str(v):{mode:metrics(groups[mode,str(v),'all']) for mode in modes} for v in range(1,25)}
    return dict(period=[str(start),str(end)],status='historical proxy; exact V3.1 not reproducible from incomplete trifecta history',
        coverage_summary=dict(archive_days=sum(x['archive'] for x in coverage.values()),normal_races=sum(x['normal'] for x in coverage.values()),odds_races=sum(x['odds'] for x in coverage.values())),coverage=coverage,
        overall={mode:metrics(groups[mode,'all','all']) for mode in modes},monthly=monthly,venue=venue,
        venue_monthly={str(v):{m:{mode:metrics(groups[mode,str(v),m]) for mode in modes} for m in monthly} for v in range(1,25)},
        learning_events=events,strict_december_replay=json.loads(strict.read_text()),
        limitations=['Historical odds use official scheduled cutoff proxy 8–13 minutes, not actual timestamp certification','Three-factor historical proxy: base/global market mix/prior-log-score expert mix; V3.0 fixed numeric weights and complete trifecta input not used in annual proxy','Daily Research model trained from zero on prior days only; no January look-ahead','December 5 strict replay reported separately when B/K or historical odds missing; no pooling unlike inputs','Virtual 100 yen stakes; retrospective selection experiment, not prospective evidence'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('raw','odds','strict','output'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    j=run(args.raw,args.odds,args.strict)
    args.output.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:j[k] for k in ('coverage_summary','overall','monthly')},ensure_ascii=False))
