"""Quantitative factor ensemble. Research-only, no live decisions."""
from collections import defaultdict,deque
from datetime import timedelta
import math
import numpy as np
from .adaptive_portfolio import distributions,prob,Selector,Config,summary

class Quant:
    """Fit expert weights only on prior completed days, with global/local shrinkage.
    Regime term is recent minus longer-run relative log score. Missing factors
    are not imputed; weights renormalize among available experts.
    """
    def __init__(self):
        self.hist=defaultdict(deque)
        self.day=None
        self.pending=[]
        self.cache={}
    def begin(self,day):
        if self.day is not None and day<=self.day:raise ValueError('nonchronological day')
        self.day=day;self.pending=[];self.cache={}
        for q in self.hist.values():
            while q and q[0][0]<day-timedelta(days=56):q.popleft()
    def advantage(self,key,n):
        x=[s for d,s in self.hist[key] if self.day-timedelta(days=n)<=d<self.day]
        return sum(x),len(x)
    def weights(self,v,names):
        key=(v,tuple(names))
        if key in self.cache:return self.cache[key]
        scores=[]
        for m in names:
            g,ng=self.advantage((0,m),56);l,nl=self.advantage((v,m),28);r,nr=self.advantage((v,m),7)
            pooled=g/(ng+100)
            local=(l+50*pooled)/(nl+50)
            recent=(r+30*local)/(nr+30)
            # Fixed, predeclared shrinkage and temperature; not fit on evaluation results.
            scores.append(3*(local+.5*(recent-local)))
        z=np.array(scores); w=np.exp(z-z.max());w/=w.sum()
        # Retain at least 25% base as a structural anchor.
        w*=.75;w[names.index('BASE')]+=.25
        self.cache[key]=w;return w
    def forecast(self,v,**inputs):
        d=distributions(**inputs)
        d={m:p for m,p in d.items() if p is not None}
        names=list(d);w=self.weights(v,names)
        q=prob(sum(x*d[m] for m,x in zip(names,w)))
        return int(np.argmax(q)),d
    def record(self,v,d,y):
        if not 0<=y<20:raise ValueError('invalid outcome')
        baseline=math.log(max(1e-9,float(d['BASE'][y])))
        for m,p in d.items():
            advantage=float(np.clip(math.log(max(1e-9,float(p[y])))-baseline,-4,4))
            self.pending.append((v,m,advantage))
    def settle(self):
        for v,m,x in self.pending:
            for key in ((v,m),(0,m)):self.hist[key].append((self.day,x))
        self.pending=[]

def compare(days,eval_start):
    """Each row holds both pre-result picks. Paired and independent selection
    results use common virtual accounting; no post-result strategy selection."""
    current=Selector(Config()); quant=Selector(Config())
    metrics=defaultdict(lambda:defaultdict(list))
    venue=defaultdict(lambda:[0,0.,0.])
    months=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    def add(name,day,cost,a,b):
        for q in (metrics[name],months[str(day)[:7]][name]):
            q['stake'].append(cost);q['current'].append(a);q['quant'].append(b)
    for day,rows in days:
        cplan=current.begin(day);qplan=quant.begin(day)
        oldrows=[];qrows=[]
        for v,r,picks,qpick,y,pay in rows:
            oldrows.append((v,r,picks,y,pay));qrows.append((v,r,{'BASE':qpick},y,pay))
            if day<eval_start:continue
            a=pay*(picks['BASE']==y);b=pay*(qpick==y)
            add('all_base_vs_quant',day,1.,a,b)
            z=venue[v];z[0]+=1;z[1]+=a;z[2]+=b
            if 'MARKET25' in picks:add('common_9_12min_quotes',day,1.,a,b)
            if v in cplan:
                m,w=cplan[v]
                if m in picks and w>0:
                    cost=w/12;add('same_current_portfolio',day,cost,cost*pay*(picks[m]==y),cost*b)
            if v in qplan:
                _,w=qplan[v]
                if w>0:
                    cost=w/12;add('same_quant_portfolio',day,cost,cost*a,cost*b)
        current.settle(day,oldrows);quant.settle(day,qrows)
    def agg(q):
        return {'races':len(q['stake']),'current':summary(q['stake'],q['current']),'quant':summary(q['stake'],q['quant'])}
    return {'paired':{k:agg(v) for k,v in metrics.items()},
            'monthly':{m:{k:agg(v) for k,v in q.items()} for m,q in months.items()},
            'venue_base_vs_quant':{v:{'races':n,'current_roi':a/n,'quant_roi':b/n} for v,(n,a,b) in sorted(venue.items())}}

def selftest():
    from datetime import date
    a=np.full(20,.01);a[0]=.81;b=np.roll(a,1)
    q=Quant();d=date(2026,1,1);q.begin(d)
    k,x=q.forecast(1,base=a,venue=b)
    before=q.weights(1,list(x)).copy()
    for _ in range(100):q.record(1,x,1)
    assert np.array_equal(before,q.weights(1,list(x)))
    q.settle();q.begin(d+timedelta(days=1))
    assert q.weights(1,list(x))[1]>before[1]
    assert q.forecast(1,base=a)[0]==0
    report=compare([(d,[(1,1,{'BASE':0},1,1,2.)])],d)
    assert report['paired']['all_base_vs_quant']['quant']['roi']==2.
    assert report['monthly']['2026-01']['all_base_vs_quant']['current']['roi']==0.
    print('PASS: prior-day learning, factor reweighting, missing-factor handling, monthly aggregation')
if __name__=='__main__':selftest()
