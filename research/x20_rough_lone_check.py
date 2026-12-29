"""Replay the fixed threshold and test the role of the original ticket count."""
from collections import Counter,defaultdict
import hashlib,json
import numpy as np
from x20_rough_diagnose import snapshot,stats,change,bootstrap,emit
from x20_rough_lone import portfolios,NAMES
from x20_rough_slots import cause
from x20_rough_forward import CURRENT
from x20_replay_cash import settle
from x20_rough_mix import metrics

def analyze(g,ks):
    return {k:stats(g,k) for k in ks}
def stress(g,k):
    rows=[e['cash'][k] for e in g]
    stakes=sum(r[2] for r in rows)
    prizes=sorted([r[4] for r in rows],reverse=True)
    gross=sum(r[3] for r in rows)
    return [round((gross-sum(prizes[:j]))*100/stakes,2) for j in (1,3,5,10,15)]
def removed(g,k,axis):
    # Sensitivity to a single date or venue, without changing the chosen rule.
    values={t:stats([e for e in g if e[axis]!=t],k)[12] for t in sorted(set(e[axis] for e in g))}
    return [min(values.values()),max(values.values()),sum(v>=100 for v in values.values()),len(values)]
def blocked(g,key):
    # Conditional on the same number of switches per day and venue. The ticket budget
    # is 3 either way. This tests the width gate, not the performance of a live strategy.
    groups=defaultdict(list)
    for e in g:
        a=e['cash']['tri'];b=e['cash']['cap3']
        groups[tuple(e[k] for k in key)].append([int(len(e['protect'])==1),a[3]-b[3],int(a[4]>=3000)-int(b[4]>=3000)])
    draws=np.zeros((20000,2));expected=np.zeros(2);observed=np.zeros(2)
    rng=np.random.default_rng(77261);movable=0
    for s in groups.values():
        a=np.array(s);n=len(s);m=a[:,0].sum()
        if not m:continue
        z=a[:,1:]
        expected+=m*z.mean(0)
        observed+=z[a[:,0]==1].sum(axis=0)
        if m==n:
            draws+=z.sum(axis=0)
            continue
        movable+=m
        for start in range(0,len(draws),500):
            chosen=np.argpartition(rng.random((500,n)),m-1,axis=1)[:,:m]
            draws[start:start+500]+=z[chosen].sum(axis=1)
    return dict(movable=int(movable),actual=observed.tolist(),mean=expected.round(2).tolist(),
      central=np.percentile(draws,[2.5,50,97.5],axis=0).round(2).tolist(),atLeast=(draws>=observed).mean(0).round(5).tolist())

def main():
    rows,g=snapshot()
    keys=[*NAMES,'protect','ref']
    for e in g:
        p=portfolios(e['protect'],e['alert15']['picks'],e['asofPrice'],e['pairs'],e['rank3'])
        assert p['cap3']==e['slots']['cap3'] and p['tri']==e['slots']['tri']
        e['bets']={**p,'protect':e['protect'],'ref':e['ref']}
        e['cash']={k:settle(e,t) for k,t in e['bets'].items()}
    for e in rows:
        if not e['slots']:
            e['bets']={k:e['ref'] if k=='ref' else e['protect'] for k in keys}
            e['cash']={k:settle(e,t) for k,t in e['bets'].items()}
    assert stats(g,'lone')[:6]==[295,47,15.93,88500,186280,97780]
    emit('candidateHash',{d:hashlib.sha256(json.dumps(sorted([[e['k'],e['minute'],e['bets']] for e in g if e['day']==d]),sort_keys=True,separators=(',',':')).encode()).hexdigest() for d in sorted(set(e['day'] for e in rows))})
    for tag,mask in [('all',lambda e:True),('early',lambda e:e['day']<'2026-12-15'),
            ('week1',lambda e:'2026-12-15'<=e['day']<='2026-12-21'),('week2',lambda e:e['day']>'2026-12-21'),
            ('current',lambda e:e['source']==CURRENT),('prior',lambda e:e['source']!=CURRENT),('t8',lambda e:e['minute']==8),
            ('without28',lambda e:e['day']<'2026-12-28')]:
        labeled=[e for e in g if mask(e)]
        emit('alert_'+tag,analyze(labeled,keys))
        emit('gain_'+tag,{k:change(labeled,k,'cap3') for k in NAMES})
        if tag in ('all','current','prior'):
            emit('whole_'+tag,analyze([e for e in rows if mask(e)],keys))
    for name,b in [('low',True),('high',False)]:
        z=[e for e in g if len(e['protect'])==1 and (e['asofPrice'][e['protect'][0]]<30)==b]
        emit('one_'+name,analyze(z,keys))
    emit('errors',{k:dict(Counter(cause(e['w'],e['bets'][k]) for e in g if e['pay']>=3000)) for k in NAMES})
    emit('zero',{k:stress(g,k) for k in keys})
    emit('permutation',{'+'.join(k):blocked(g,k) for k in [['day'],['v'],['day','v']]})
    for axis in ['day','v']:
        emit('paired_'+axis,bootstrap(rows,g,keys,axis))
        emit('full_'+axis,bootstrap(rows,rows,keys,axis))
        emit('drop_'+axis,{k:removed(g,k,axis) for k in NAMES})
        for k in NAMES:
            emit(axis+'_'+k,{t:stats([e for e in g if e[axis]==t],k) for t in sorted(set(e[axis] for e in rows))})
    emit('complete',True)
if __name__=='__main__':main()
