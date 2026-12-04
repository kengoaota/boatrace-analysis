"""Research-only fixed base + venue spices + weekly portfolio. No live orders.
Input: immutable pre-result forecast probabilities and verified/prior-only quotes.
Accounting: virtual unit stakes; no real-money decisions. Historical minute labels
are proxies, not certified live 9-minute observations.
"""
from collections import defaultdict, Counter
from dataclasses import dataclass
from datetime import date, timedelta
import math
import numpy as np

WINDOWS=(7,14,21,28)
METHODS=('BASE','VENUE','RECENT','MARKET25','MARKET50','MOVE25','VENUE_MARKET','EXHIBITION','EXHIBITION_MARKET','WEATHER')
@dataclass(frozen=True)
class Config:
    period:int=7
    weights:tuple=(.15,.35,.20,.30)
    min28:int=35
    min14:int=15
    prior_n:int=25
    prior_roi:float=.75
    switch_margin:float=.05
    max_share:float=.25
    risk_penalty:float=.5
    min_pair:int=20
    min_coverage:float=.5
    stop_roi:float=.90
    portfolio:str='correlation'
    def __post_init__(self):
        if self.period<1 or len(self.weights)!=4 or min(self.weights)<0 or not math.isclose(sum(self.weights),1):
            raise ValueError('invalid evaluation windows')
        if not 0<self.max_share<=1 or self.min28<1 or self.min14<1 or self.min_pair<1:
            raise ValueError('invalid thresholds')
        if self.portfolio not in ('equal','roi','risk','correlation'):
            raise ValueError('unknown portfolio mode')

def prob(x):
    if x is None: return None
    x=np.asarray(x,dtype=float)
    if x.shape!=(20,) or not np.isfinite(x).all() or (x<0).any() or x.sum()<=0: return None
    return x/x.sum()

def mix(a,b,w):
    if b is None: return None
    return prob((1-w)*a+w*b)

def market(odds):
    if odds is None: return None
    x=np.asarray(odds,dtype=float)
    if x.shape!=(20,) or not np.isfinite(x).all() or (x<=0).any():return None
    return prob(1/x)

def distributions(base,venue=None,recent=None,odds10=None,odds15=None,odds20=None,exhibition=None,weather=None):
    """Spices are separate and optional. Missing weather never blocks BASE."""
    a=prob(base)
    if a is None: raise ValueError('invalid baseline distribution')
    b,c,e,w=map(prob,(venue,recent,exhibition,weather))
    m=market(odds10); m15=market(odds15); m20=market(odds20)
    move=None
    if m is not None and (m15 is not None or m20 is not None):
        old=m15 if m15 is not None else m20
        change=np.clip(np.log(np.maximum(m,1e-12)/np.maximum(old,1e-12)),-1,1)
        move=prob(a*np.exp(.25*change))
    bm=mix(a,b,.5); em=mix(a,e,.25)
    return {'BASE':a,'VENUE':bm,'RECENT':mix(a,c,.5),'MARKET25':mix(a,m,.25),
            'MARKET50':mix(a,m,.5),'MOVE25':move,'VENUE_MARKET':mix(bm,m,.25) if bm is not None else None,
            'EXHIBITION':em,'EXHIBITION_MARKET':mix(em,m,.25) if em is not None else None,
            'WEATHER':mix(a,w,.05)}

def candidates(**kwargs):
    # Fixed one-candidate rule across all methods, so comparisons are interpretable.
    return {m:int(np.argmax(p)) for m,p in distributions(**kwargs).items() if p is not None}

def summary(stakes,paid):
    stakes=np.array(stakes,float); paid=np.array(paid,float)
    n=float(stakes.sum()); ret=float(paid.sum())
    pnl=np.cumsum(paid-stakes)
    peak=np.maximum.accumulate(np.r_[0.,pnl])
    dd=float(np.max(peak-np.r_[0.,pnl]))
    return {'units':n,'return_units':ret,'roi':ret/n if n else None,'profit_units':ret-n,'drawdown_units':dd}

class Selector:
    def __init__(self,cfg=Config()):
        self.cfg=cfg
        self.history=defaultdict(list) # key=(venue,method); (day,race,return_units)
        self.opportunities=defaultdict(list)
        self.selected={}
        self.weights={}
        self.last_day=None
        self.last_review=None
        self.audit=[]
        self.parked=set()

    def stats(self,v,m,day):
        c=self.cfg
        rows=[r for r in self.history[v,m] if day-timedelta(days=28)<=r[0]<day]
        windows={}; daily=defaultdict(list)
        for d,r,p in rows:daily[d].append(p)
        for n in WINDOWS:
            r=[p for d,_,p in rows if d>=day-timedelta(days=n)]
            windows[n]={'n':len(r),'roi':sum(r)/len(r) if r else None,
                        'shrunk':(sum(r)+c.prior_n*c.prior_roi)/(len(r)+c.prior_n)}
        old=[p for d,_,p in rows if d<day-timedelta(days=14)]
        recent=windows[14]
        trend=recent['roi']-sum(old)/len(old) if old and recent['roi'] is not None else None
        values=np.array([np.mean(daily[d]) for d in sorted(daily)])
        uncertainty=float(np.std(values,ddof=1)/math.sqrt(len(values))) if len(values)>1 else 1.
        score=sum(w*windows[n]['shrunk'] for n,w in zip(WINDOWS,c.weights))-c.risk_penalty*uncertainty
        opportunities=sum(day-timedelta(days=28)<=d<day for d,_ in self.opportunities[v])
        coverage=windows[28]['n']/opportunities if opportunities else 0.
        qualified=(windows[28]['n']>=c.min28 and recent['n']>=c.min14 and coverage>=c.min_coverage
                   and len(daily)>=3 and recent['roi']>=1. and score>=1.
                   and (trend is None or trend>=-.05))
        return {'windows':windows,'score':float(score),'trend':trend,'qualified':bool(qualified),
                'coverage':coverage,'uncertainty':uncertainty,'daily':{d:float(np.mean(x))-1 for d,x in daily.items()}}

    def paired_delta(self,v,new,old,day):
        start=day-timedelta(days=28)
        a={(d,r):p for d,r,p in self.history[v,new] if start<=d<day}
        b={(d,r):p for d,r,p in self.history[v,old] if start<=d<day}
        keys=sorted(set(a)&set(b))
        return (float(np.mean([a[k]-b[k] for k in keys])) if keys else None,len(keys))

    def allocation(self,stats):
        c=self.cfg
        chosen=sorted(stats)
        if not chosen:return {}
        quality={v: max(.01,stats[v]['score']-1) for v in chosen}
        if c.portfolio=='equal': raw={v:1. for v in chosen}
        else:
            raw=quality.copy()
            if c.portfolio in ('risk','correlation'):
                raw={v:quality[v]/max(.10,stats[v]['uncertainty']) for v in chosen}
            if c.portfolio=='correlation':
                # Positive co-movement penalty; use shared active days only.
                # Unknown correlation is conservative, not treated as diversification.
                for v in chosen:
                    correlations=[]
                    for u in chosen:
                        if u==v: continue
                        x,y=stats[v]['daily'],stats[u]['daily']
                        ds=sorted(set(x)&set(y))
                        av=np.array([x[d] for d in ds]); bv=np.array([y[d] for d in ds])
                        corr=.5
                        if len(ds)>=8 and av.std()>1e-9 and bv.std()>1e-9:
                            corr=max(0.,float(np.corrcoef(av,bv)[0,1]))
                        correlations.append(corr)
                    raw[v]/=1+(sum(correlations)/len(correlations) if correlations else 0)
        # Capped allocation of hypothetical exposure; unallocated mass remains idle.
        out={}; remaining=1.; left=set(chosen)
        while left and remaining>1e-12:
            denom=sum(raw[v] for v in left)
            cap=[v for v in sorted(left) if remaining*raw[v]/denom>c.max_share]
            if not cap:
                out.update({v:remaining*raw[v]/denom for v in sorted(left)})
                break
            for v in cap: out[v]=c.max_share; remaining-=c.max_share;left.remove(v)
        return out

    def begin(self,day):
        if self.last_day is not None and day<=self.last_day:raise ValueError('days must increase')
        self.last_day=day
        review=self.last_review is None or (day-self.last_review).days>=self.cfg.period
        if review:
            self.last_review=day
            self.parked.clear()
            selected={}
            eligible={}
            for v in range(1,25):
                stats={m:self.stats(v,m,day) for m in METHODS}
                pool=sorted((m for m,s in stats.items() if s['qualified']),key=lambda m:(-stats[m]['score'],m))
                old=self.selected.get(v)
                pick=pool[0] if pool else None
                if old in pool and pick!=old:
                    delta,n=self.paired_delta(v,pick,old,day)
                    if n<self.cfg.min_pair or delta is None or delta<self.cfg.switch_margin or stats[pick]['score']-stats[old]['score']<self.cfg.switch_margin:
                        pick=old
                if pick is not None:
                    selected[v]=pick;eligible[v]=stats[pick]
                self.audit.append({'date':str(day),'venue':v,'old':old,'selected':pick,
                                   'methods':{m:{k:x for k,x in s.items() if k!='daily'} for m,s in stats.items()}})
            self.selected=selected;self.weights=self.allocation(eligible)
        else:
            # Between reviews only park persistent deterioration; never replace with a new method.
            for v,m in self.selected.items():
                s=self.stats(v,m,day);a,b=s['windows'][14],s['windows'][28]
                if a['n']>=self.cfg.min14 and b['n']>=self.cfg.min28 and a['roi']<self.cfg.stop_roi and b['roi']<1:
                    self.parked.add(v)
        return {v:(m,self.weights.get(v,0.)) for v,m in self.selected.items() if v not in self.parked}

    def settle(self,day,rows):
        if day!=self.last_day:raise ValueError('settlement must follow same day begin')
        seen=set()
        for v,r,picks,winning,payment in rows:
            if (v,r) in seen:raise ValueError('duplicate race')
            seen.add((v,r))
            if not 1<=v<=24 or not 1<=r<=12 or not 0<=winning<20 or not math.isfinite(payment) or payment<.7:
                raise ValueError('invalid settled race')
            self.opportunities[v].append((day,r))
            for m,k in picks.items():
                if m not in METHODS or not 0<=k<20:raise ValueError('invalid candidate')
                self.history[v,m].append((day,r,payment if k==winning else 0.))

def backtest(days,configs,eval_start):
    """days: sequential (date, pre-result picks + settled outcomes).
    Each method and portfolio sees only settled previous days. Same-race
    paired baseline reported separately. No selecting best config on holdout.
    """
    selectors={name:Selector(cfg) for name,cfg in configs.items()}
    series={name:defaultdict(list) for name in configs}
    allbase=defaultdict(list)
    for day,rows in days:
        plans={name:s.begin(day) for name,s in selectors.items()}
        if day>=eval_start:
            base=[(1.,pay if picks['BASE']==y else 0.) for v,r,picks,y,pay in rows if 'BASE' in picks]
            allbase['stake'].append(sum(x[0] for x in base));allbase['paid'].append(sum(x[1] for x in base))
            for name,plan in plans.items():
                stake=paid=matched=hits=bets=0.
                for v,r,picks,y,pay in rows:
                    if v not in plan:continue
                    m,w=plan[v]
                    if m not in picks or w<=0:continue
                    cost=w/12 # hypothetical max one unit per venue-day, no leverage
                    stake+=cost;paid+=cost*pay*(picks[m]==y);matched+=cost*pay*(picks['BASE']==y)
                    bets+=1;hits+=picks[m]==y
                q=series[name]
                q['stake'].append(stake);q['paid'].append(paid);q['matched'].append(matched)
                q['bets'].append(bets);q['hits'].append(hits);q['date'].append(str(day))
        for s in selectors.values():s.settle(day,rows)
    result={}
    for name,q in series.items():
        m=summary(q['stake'],q['paid']);b=summary(q['stake'],q['matched'])
        m.update(bets=int(sum(q['bets'])),hits=int(sum(q['hits'])),paired_baseline=b,
                 idle_days=sum(x==0 for x in q['stake']),monthly={})
        m['hit_rate']=m['hits']/m['bets'] if m['bets'] else None
        for month in sorted({d[:7] for d in q['date']}):
            idx=[i for i,d in enumerate(q['date']) if d.startswith(month)]
            m['monthly'][month]=summary([q['stake'][i] for i in idx],[q['paid'][i] for i in idx])
        result[name]=m
    return {'fixed_baseline':summary(allbase['stake'],allbase['paid']),'variants':result}

def selftest():
    a=np.full(20,.01);a[0]=.81
    assert candidates(base=a)=={'BASE':0}
    assert 'MARKET25' not in candidates(base=a,odds10=[0]*20)
    assert 'WEATHER' not in candidates(base=a)
    s=Selector(Config(min28=6,min14=3,prior_n=1,risk_penalty=0,min_pair=3))
    d=date(2026,1,1)
    for i in range(42):
        t=d+timedelta(days=i);plan=s.begin(t)
        if i==0:assert not plan
        # BASE loses, VENUE wins during warmup; switch only at review.
        s.settle(t,[(1,r,{'BASE':0,'VENUE':1},1,2.) for r in range(1,7)])
        if i==28:assert plan[1][0]=='VENUE' and 0<plan[1][1]<=.25
    assert sum(s.weights.values())<=1
    # A future outcome must not change an already computed plan.
    t=d+timedelta(days=42);before=s.begin(t)
    s.settle(t,[(1,1,{'BASE':0,'VENUE':1},0,10.)])
    assert before[1][0]=='VENUE'
    try:s.begin(t);raise AssertionError('duplicate day accepted')
    except ValueError:pass
    assert summary([1,1,1],[0,3,0])['drawdown_units']==1
    print('PASS: missing optional inputs, prior-day selection, scheduled review, capped allocation, settlement ordering, drawdown')

if __name__=='__main__':selftest()
