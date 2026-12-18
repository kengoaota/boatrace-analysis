"""Exact V3 weekly selection, prospective research only.
All 36 rule outcomes are shadow recorded before cutoff. Selection uses only
prior completed days and one canonical saved record per race.
"""
from datetime import date,datetime,timedelta
from pathlib import Path
from collections import defaultdict
import json,math,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v3.0-saved-input-connector-20261205'))
from connect_saved import C,O,KEY,G,probs
ANCHOR=date(2026,8,18)
RULES=[(name,cap,ev) for name in ('base','global','venue_shrink') for cap in (8,15,30) for ev in (.9,1.,1.1,1.2)]
def rule_key(name,cap,ev):return f'{name}:{cap}:{ev}'
def week_start(day):return ANCHOR+timedelta(days=((day-ANCHOR).days//7)*7)
def candidates(x,v,record,report,reference=False):
    f,t=(record['pages'][k] for k in ('odds3f','odds3t'))
    od=np.array([f['odds'][KEY(c)] for c in C]); market=1/od;market/=market.sum()
    p3=np.array([1/t['odds'][KEY(c)] for c in O])@G;p3/=p3.sum()
    w=report['weights'];base=probs(x,w['base']);local=probs(x,w['local_base'][str(v)])
    F=np.log(np.maximum(np.stack([base,local,market,p3],1),1e-12))
    def soft(z):
        p=np.exp(z-z.max());return p/p.sum()
    qs={'base':base,'global':soft(F@w['global_blend']),'venue_shrink':soft(F@w['local_blends'][str(v)])}
    ratio=np.clip(np.stack([np.ones(20),np.log(od),np.log(np.maximum(p3,1e-12)/np.maximum(market,1e-12))],1)@w['payout'],.35,1.5)
    out={}
    for name,cap,ev in RULES:
        q=qs[name];e=q*od*ratio;valid=(od>=1.1)&(od<=cap)&(q>=.06)
        j=int(np.argmax(np.where(valid,e,-1))) if valid.any() else int(q.argmax())
        passed=bool(valid[j] and e[j]>=ev)
        out[rule_key(name,cap,ev)]=dict(combination=KEY(C[j]),probability=float(q[j]),observed_odds=float(od[j]),expected_return=float(e[j])) if passed or reference else None
    return out
def select(rows,day):
    start=week_start(day);lo=max(date(2026,8,8),start-timedelta(days=28))
    stats=defaultdict(list);seen=set()
    for row in rows:
        d=date.fromisoformat(row['date']);v=int(row['venue']);key=(d,v,int(row['race']))
        if not lo<=d<start or key in seen:continue
        seen.add(key)
        for name,cap,ev in RULES:
            k=rule_key(name,cap,ev);c=row['candidates'].get(k)
            if c is not None:stats[v,k].append(row['payout'] if c['combination']==row['winner'] else 0)
    plan={}
    for v in range(1,25):
        opts=[];refs=[];max_n=0
        for name,cap,ev in RULES:
            k=rule_key(name,cap,ev);p=stats[v,k];n=len(p);max_n=max(max_n,n)
            if n:
                trimmed=100*(sum(p)-max(p))/(100*n)
                score=(trimmed*n+75*35)/(n+35)
                refs.append((score,k,n))
                if n>=25:opts.append((score,k,n))
        best=max(opts,default=None)
        plan[str(v)]={'rule':best[1],'prior_score':best[0],'prior_bets':best[2],'status':'selected'} if best and best[0]>=100 else {'rule':None,'prior_score':best[0] if best else None,'prior_bets':best[2] if best else max_n,'status':'score_below_100' if best else 'insufficient_prior_bets'}
        ref=best or max(refs,default=None)
        plan[str(v)]['reference_rule']=ref[1] if ref else None
        plan[str(v)]['reference_samples']=ref[2] if ref else 0
    return dict(model='quant-v3.0-weekly-venue',week_start=str(start),week_end=str(start+timedelta(days=6)),prior_from=str(lo),prior_through=str(start-timedelta(days=1)),settled_races=len(seen),venues=plan,research_only=True)
def valid_observation_time(p,d):
    """Accept both verified historical slot 10 and the live slot 8."""
    cut=datetime.fromisoformat(p['cutoff'])
    at=datetime.fromisoformat(p['calculated_at'])
    slot=int(p.get('timed_slot',10))
    if slot not in (8,10):return False
    lower,upper=(420,540) if slot==8 else (540,720)
    fetched=[datetime.fromisoformat(t) for t in p['odds_fetched_at']]
    saved=datetime.fromisoformat(p.get('save_attempt_at',p['calculated_at']))
    return (len(fetched)==2 and cut.date()==d and at.date()==d
            and all(lower<=(cut-t).total_seconds()<=upper for t in fetched)
            and max(fetched)<=at<=saved<cut)
def settled(raw,results,day,parser,*,start=None,lo=None):
    start=week_start(day) if start is None else start
    lo=max(date(2026,8,8),start-timedelta(days=28)) if lo is None else lo
    if not lo<=start<=day:raise ValueError('invalid settlement window')
    rows=[];missing=[];d=lo
    while d<start:
        paths=sorted((results/'shadow'/str(d)/'races').glob('*.json'))
        if not paths:missing.append(str(d));d+=timedelta(days=1);continue
        b,k=(raw/(kind+d.strftime('%y%m%d')+'.lzh') for kind in 'BK')
        if not b.is_file() or not k.is_file():missing.append(str(d));d+=timedelta(days=1);continue
        pp=parser.program(parser.text(b));rr=parser.results(parser.text(k))
        # Earliest verified pre-cutoff record per race; no hindsight replacements.
        eligible={}
        for path in paths:
            try:
                p=json.loads(path.read_text()); c=p['weekly_candidates'];v,r=map(int,p['key'].split('-'))
                if p.get('quality')!='prospective_research_only' or set(c)!={rule_key(*x) for x in RULES}:continue
                cut=datetime.fromisoformat(p['cutoff']);at=datetime.fromisoformat(p['calculated_at'])
                if not valid_observation_time(p,d):continue
                if p.get('history_through')!=str(d-timedelta(days=1)):continue
                if any(x is not None and (x['combination'] not in {KEY(z) for z in C} or not math.isfinite(x['expected_return'])) for x in c.values()):continue
                if (v,r) not in eligible or at<eligible[v,r][0]:eligible[v,r]=(at,p)
            except (KeyError,ValueError,TypeError,OSError):continue
        for (v,r),(_,p) in eligible.items():
            if (v,r) not in rr:continue
            lanes,pay,_=rr[v,r]
            if parser.validate(pp.get((v,r),{}),lanes,pay)!='分析対象':continue
            w,y=next(iter(pay['３連複'].items()))
            rows.append(dict(date=str(d),venue=v,race=r,candidates=p['weekly_candidates'],winner=KEY(tuple(sorted(w))),payout=y))
        d+=timedelta(days=1)
    return rows,missing
def attach(result,c,plan,v,reference_candidates=None):
    chosen=plan['venues'][str(v)];rule=chosen['rule']
    result['weekly_candidates']=c
    result['weekly_prediction']={'model':'quant-v3.0-weekly-venue','week_start':plan['week_start'],'rule':rule,'prior_score':chosen['prior_score'],'prior_bets':chosen['prior_bets'],'status':chosen['status'] if not rule else ('research_candidate' if c[rule] is not None else 'rule_not_met'),'candidate':c[rule] if rule else None,'research_only':True}
    if reference_candidates and result['weekly_prediction']['candidate'] is None:
        ref=rule or chosen.get('reference_rule')
        result['weekly_prediction'].update(reference_rule=ref,reference_candidate=reference_candidates.get(ref) if ref else None,reference_only=True)
    return result
