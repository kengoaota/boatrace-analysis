"""Falsification and coverage checks on frozen tickets through 2026-12-29.
No staging, training, retrospective fill, daily run or publishing.
"""
from collections import defaultdict,Counter
from pathlib import Path
from datetime import datetime
import json,math
import numpy as np
from x20_trio_history import records,read,READ,FOLDER,BEFORE,CURRENT,describe,resample,change,emit,digest,settle,cash
from x20_trio_check import inputs,TICKET,PAYOUT,ready,fragility,paired_effect
import x20_trio_gate as gate

METHODS=['paired','gate','price','overlap','fit0','place','prefix','ref']
def resolution(data,keys):
    from timing_deep_20261227 import cash as tri
    from independent_five_exacta_20261226 import settled
    why=Counter();cases=[]
    for d in ('18','21','22','25','26'):
        day='2026-12-'+d
        root=Path('through26/live')/day
        for k,s in READ(root/'schedule.json')['races'].items():
            if (day,k) in data:continue
            p=root/'results'/(k+'.json')
            raw=READ(p) if p.is_file() else {}
            a=raw.get('status','absent')
            if a=='confirmed':
                c=s.get('deadline_jst');f=raw.get('fetched_at')
                if not c or not f:a='no_cutoff_or_fetch'
                elif datetime.fromisoformat(f)<=datetime.fromisoformat(day+'T'+c+':00+09:00'):a='before_close'
                else:
                    t=tri(raw)[0];y=settled(p)
                    if len(t)!=1:a='three_'+str(len(t))
                    elif not y or len(y)!=1:a='two_'+str(len(y or []))
                    elif tuple(map(int,next(iter(t))[:2])) not in y:a='inconsistent'
                    else:a='unique_but_not_cached'
            cases.append((day,k,s.get('status'),a));why[a]+=1
    assert len(cases)==28
    none=[]
    for key,r in data.items():
        if key[0]<'2026-12-09' or key in keys or ready(r,5)!='ready':continue
        o=r['windows']['5']
        none.append([*key,len(o['pairs']),int(all(o['t'][0] in p for p in o['pairs'][2:]))])
    assert len(none)==5
    emit('audit',dict(absent=why,cases=cases,noRef=none))

def rule(p,book):
    plan=p['t'];q=plan['paired'][0]
    a,long,similar=gate.choose(plan,book)
    # Same first two boats or any other ticket, matched to slot 3 by pre-race odds.
    def near(seq):return min(seq,key=lambda t:(abs(math.log(book[t]/book[q[2]])),t))
    other=[t for t in book if t not in q]
    any3=near(other)
    same=near([t for t in other if t[:2]==q[2][:2]])
    assert all(t not in q for t in (same,any3))
    return dict(gate=a,price='fit0' if long else 'paired',overlap='fit0' if similar else 'paired',
            place=q[:2]+[any3],prefix=q[:2]+[same],priceRatios=[book[t]/book[q[2]] for t in (any3,same)])
def report(g):
    a=[e for e in g if e['alert']]
    actual=gate.score([(e,e['t'] if e['alert'] else {},e['plan'].get('gate','paired')) for e in g])
    assert actual['gate']==describe([cash(e,'gate') for e in g])[:10]+[describe([cash(e,'gate') for e in g])[12]]
    return dict(main=actual,flags={m:describe([cash(e,m) for e in a]) for m in METHODS},
        full={m:describe([cash(e,m) for e in g]) for m in METHODS},
        delta={m:change(a,m,'paired') for m in METHODS},
        stress={m:fragility(g,m,'paired') for m in METHODS},
        tail={m:describe([settle(e,[e['plan'][m][2] if m!='paired' else e['t']['paired'][0][2]]) for e in a]) for m in ('paired','place','prefix')})
def placebo(z):
    # Fixed number of exchanges in each day. Random subset of available alerts.
    rng=np.random.default_rng(301229)
    n=20000
    hits=np.zeros(n);gain=np.zeros(n)
    for day in sorted({e['day'] for e in z}):
        a=[e for e in z if e['day']==day and e['alert']]
        keep=sum(e['plan']['gate']=='fit0' for e in a)
        if not keep:continue
        idx=rng.random((n,len(a))).argsort(axis=1)[:,:keep]
        diff=np.array([cash(e,'fit0')[3]-cash(e,'paired')[3] for e in a])
        add=np.array([int(cash(e,'fit0')[4]>0)-int(cash(e,'paired')[4]>0) for e in a])
        gain+=diff[idx].sum(axis=1)
        hits+=add[idx].sum(axis=1)
    delta=change(z,'gate','paired')
    one=lambda y,obs:dict(actual=obs,placebo=np.percentile(y,[2.5,50,97.5]).round(2).tolist(),atLeast=round(float((y>=obs).mean()),4))
    return dict(yen=one(gain,delta[-1]),wins=one(hits,delta[0]-delta[1]),
        atLeastBoth=round(float(((hits>=delta[0]-delta[1])&(gain>=delta[-1])).mean()),4))
def probe(e):
    # Isolated plumbing checks for the prospective hook. No future race in inputs.
    s={};write=lambda k,v:s.update({k:v})
    gate.report([(e,e['t'])],{},write)
    assert not s
    assert gate.score([(e,e['t'],'fit0')])['gate'][:7]==describe([e['cash']['gate']])[:7]
    no=dict(e,trio=None)
    assert gate.score([(no,e['t'],'fit0')])['missing']==1
    assert gate.score([(no,{},'paired')])['missing']==0
    assert gate.score([])['gate'][0]==0
def main():
    meta=READ(FOLDER/'meta.json')
    assert meta['prediction']==TICKET and meta['settlement']==PAYOUT
    p=read('tickets')
    assert digest(p)==TICKET
    data=inputs()
    assert len(data)==4586
    locked={}
    for v in p:
        k=v['day'],v['k']
        o=data[k]['windows'][str(v['minute'])]
        assert o['decision']==v['decision']
        locked[k]=rule(v,o['od3']) if v['flag']=='alert' else {}
    emit('sealed',{d:digest(sorted([[k,v] for k,v in locked.items() if k[0]==d])) for d in sorted(meta['dayCounts'])})
    resolution(data,locked)
    z=records()
    for e in z:
        k=e['day'],e['k'];t=locked[k];e['plan']=t
        e.update(protect=e['t']['protect'][0],ref=e['t']['ref'][0])
        if not e['alert']:continue
        for m in ('gate','price','overlap'):e['cash'][m]=e['cash'][t[m]]
        for m in ('place','prefix'):e['cash'][m]=settle(e,t[m])
    a=[e for e in z if e['alert']]
    example=next(e for e in a if e['plan']['gate']=='fit0')
    probe(example)
    assert len(a)==331
    rates=np.array([e['plan']['priceRatios'] for e in a])
    emit('price_match',dict(median=np.median(rates,axis=0).round(4).tolist(),
        within10pct=(np.abs(rates-1)<=.1).sum(0).tolist(),
        logError=np.median(np.abs(np.log(rates)),axis=0).round(4).tolist()))
    current=[e for e in z if e['src']==CURRENT]
    groups={'all':z,'older':[e for e in z if e['day']<BEFORE],
            'last2':[e for e in z if e['day']>=BEFORE],'day29':[e for e in z if e['day']=='2026-12-29'],
            'current':current,'dual':[e for e in z if e['dual']],
            'noRefund':[e for e in z if not e['refund']],'T8':[e for e in z if e['minute']==8],
            'currentEarly':[e for e in current if e['day']<BEFORE],
            'unknown':[e for e in z if e['src']=='unknown']}
    for name,g in groups.items():
        emit('out_'+name,report(g))
        if name in ('all','older','current','last2'):emit('placebo_'+name,placebo(g))
    for tag,g in [('all',z),('current',current)]:
        resample(g,METHODS,False,'paired',tag)
        resample(g,METHODS,False,'ref',tag+'_vs_ref')
    for field in ('day','v'):
        for key in sorted({e[field] for e in z}):
            g=[e for e in z if e[field]==key]
            emit('by_'+field+'_'+key,dict(whole=describe([cash(e,'gate') for e in g]),
                changed=sum(e['plan'].get('gate')=='fit0' for e in g),
                delta=change(g,'gate','paired'),
                counterfactual={m:change(g,m,'paired') for m in ('place','prefix')}))
    for x in (False,True):
        for y in (False,True):
            g=[e for e in a if (e['plan']['price']=='fit0')==x and (e['plan']['overlap']=='fit0')==y]
            emit('group_'+str(int(x))+str(int(y)),dict(n=len(g),fit0=paired_effect(g,'fit0'),paired=describe([cash(e,'paired') for e in g])))
    emit('complete',True)
if __name__=='__main__':main()
