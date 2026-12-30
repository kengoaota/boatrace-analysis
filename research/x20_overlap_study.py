"""Attempt to de-risk a fixed X20 budget. Compare choices by paired replay only."""
import numpy as np
from collections import Counter
from x20_stability_scan import (freeze,plan,canon,replace,point,clean,P3,BEFORE,CURRENT,groups,compare,
    emit,digest,describe,change,cash,resample,fragility)
from x20_spread_guard import overlap,exchange,score
from x20_trio_check import paired_effect
from x20_shadow_direction import P2

KEYS='gate pair setPair joint jointF inverse allSecond sameFirst premium discount shortF splitF both'.split()
def candidates(p,obs):
    z=plan(p,obs)
    src=z['bets']['gate']
    q,s,_=src
    o={m:src for m in KEYS}
    tag='unchanged'
    if p['flag']=='alert':
        pair,same=overlap(q,s)
        tag=('pair' if pair else '')+('set' if same else '') or 'neither'
        alt=replace(q,s,len(q)-2,'2')
        if pair:o['pair']=alt
        if same:o['setPair']=alt
        o['joint']=exchange(q,s)
        if pair or same:
            o['jointF']=replace(q,s,len(q)-2,'F')
            assert o['joint']==alt
        else:o['inverse']=alt
        o['allSecond']=alt
        if any(k[0]==q[-2][0] for k in q[:-2]+q[-1:]):o['sameFirst']=alt
        assert all(q[-1] in x for x,y,u in o.values())
        o['both']=o['joint']
    else:
        three=clean(obs.get('od3'),P3);two=clean(obs.get('od2'),P2);a=q[0]
        if three and two and three[a]<100:
            price=two[a[:2]]
            equiv=1/sum(1/three[k] for k in sorted(three) if k[:2]==a[:2])
            if price>=1.15*equiv:o['premium']=replace(q,s,0,'2')
            if price*1.15<=equiv:o['discount']=replace(q,s,0,'2')
        if three and three[a]<15:
            order=sorted(three[k] for k in three if canon(k)==canon(a))
            o['shortF']=replace(q,s,0,'F')
            if order[1]<=order[0]*1.5:o['splitF']=o['shortF']
        if p['src']==CURRENT:o['both']=o['splitF']
    return dict(bets=o,detail=tag)

def placebo(z):
    rng=np.random.default_rng(202612302)
    draws=np.zeros(20000)
    for d in sorted({e['day'] for e in z}):
        g=[e for e in z if e['alert'] and e['day']==d]
        n=sum(e['choices']['gate']!=e['choices']['joint'] for e in g)
        if not n:continue
        idx=rng.random((len(draws),len(g))).argsort(axis=1)[:,:n]
        diff=np.array([cash(e,'allSecond')[3]-cash(e,'gate')[3] for e in g])
        draws+=diff[idx].sum(axis=1)
    d=change(z,'joint','gate')[-1]
    return dict(earned=d,reference=np.percentile(draws,[2.5,50,97.5]).round(2).tolist(),atLeast=float(np.mean(draws>=d)))
def net(g,m):
    sums=Counter()
    for e in g:
        row=cash(e,m)
        sums[e['day'],e['v']]+=row[3]-row[2]
    days=Counter();venues=Counter()
    for (d,v),t in sums.items():days[d]+=t;venues[v]+=t
    day=days.most_common(1)[0][0];v=venues.most_common(1)[0][0]
    return dict(day=day,venue=v,afterBoth=sum(t for (d,w),t in sums.items() if d!=day and w!=v))
def main():
    z=freeze(candidates);views=groups(z)
    assert len(z)==2868
    for e in z:
        assert score(e,e['choices']['joint'])==cash(e,'joint')
        assert cash(e,'joint')[2]==cash(e,'gate')[2]
        assert not cash(e,'gate')[4] or cash(e,'joint')[4]
    views['noTail']=[e for e in z if e['pay']<10000]
    views['changed']=[e for e in z if e['choices']['gate']!=e['choices']['joint']]
    views['currentEarly']=[e for e in views['current'] if e['day']<BEFORE]
    views['currentAlert']=[e for e in views['current'] if e['alert']]
    for tag,g in views.items():
        emit('study_'+tag,compare(g,KEYS))
        emit('stress_'+tag,dict(changes=Counter(e['info'] for e in g if e['alert']),
             vsGate=fragility(g,'joint','gate'),vsRef=fragility(g,'joint','ref'),vsK3=fragility(g,'joint','K3'),
             vsPaired=fragility(g,'joint','paired'),omit=net(g,'joint'),placebo=placebo(g) if tag in ('all','current','early') else {}))
        if tag in ('all','current','early','late','d29'):
            h=[e for e in g if e['alert']]
            emit('source_'+tag,{m:paired_effect(h,m) for m in ('pair','joint','setPair')})
            # paired_effect uses paired, add the exact gate-relative flow separately.
            flow=Counter()
            for e in h:
                a,b=cash(e,'joint'),cash(e,'gate')
                if a[4] and not b[4]:flow['addedCash']+=a[4]
                if a[4] and b[4]:flow['retainedDiff']+=a[4]-b[4]
                flow['refundDiff']+=a[5]-b[5]
                flow['payout3000Diff']+=int(a[4]>=3000)-int(b[4]>=3000)
            emit('flow_'+tag,flow)
    for tag,g in [('all',z),('current',views['current'])]:
        resample(g,KEYS,False,'gate',tag)
        resample(g,['joint','gate','paired','ref'],False,'ref',tag+'_vs_ref')
    for f in ('day','v'):
        for k in sorted({e[f] for e in z}):
            g=[e for e in z if e[f]==k]
            emit(f+'_'+k,compare(g,['gate','joint']))
    emit('complete',True)
if __name__=='__main__':main()
