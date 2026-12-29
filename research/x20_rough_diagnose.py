"""Read-only error analysis. Dates/venues with no alerts stay in the sampling frame."""
from collections import Counter
from pathlib import Path
import hashlib,json
import numpy as np
import x20_skip_depth as lab
from x20_skip_depth import emit,quant
from x20_replay_cash import settle
from x20_rough_forward import digest,CURRENT
from x20_rough_stress import replay
from x20_rough_slots import design,cause,frontier
from x20_rough_mix import metrics,mix

def snapshot():
    parent=lab.decisions
    def capture(obs,kind,pred,e):
        parent(obs,kind,pred,e)
        if e.get('ref'):
            e['slots']=design(obs['od3'],obs['pairs'],obs['t'],e['K3'],e['protect'])
            if e['slots']:e['asofPrice']=obs['od3']
    lab.decisions=capture
    try:rows=replay()
    finally:lab.decisions=parent
    prior=json.loads(Path('research/results/x20_rough_stress_20261229.json').read_text())
    hashes={}
    for d,expected in sorted(prior['stress']['by_day'].items()):
        daily=[e for e in rows if e['day']==d]
        assert digest([(e,e['alert15']) for e in daily])==expected[-1]
        panel=sorted([[e['k'],e['minute'],e['slots']] for e in daily if e['slots']])
        hashes[d]=hashlib.sha256(json.dumps(panel,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert len(hashes)==20
    alerts=[]
    for e in rows:
        q=e['slots'];b=e['alert15']
        assert bool(q)==(b['status']=='alert')
        if not q:continue
        assert q['tri']==b['picks'] and q['cap3']==mix(e['protect'],b['picks'],e['ref'])['cap3']
        e['priced']=e['asofPrice'][e['w']]
        e['bets']={**q,'protect':e['protect'],'ref':e['ref']}
        e['cash']={k:settle(e,t) for k,t in e['bets'].items()}
        alerts.append(e)
    assert len(alerts)==295 and sum(e['pay']>=3000 for e in alerts)==183
    for k in ['cap3','tri','protect','ref']:
        assert stats(alerts,k)==prior['mix']['alert_all'][k]
    emit('matched',dict(days=20,alerts=len(alerts),reproduced=['tri','cap3','protect','ref']))
    emit('hashSlot',hashes)
    return rows,alerts

def stats(g,k):
    return metrics([e['cash'][k] for e in g])
def status(g,k):
    c=Counter(cause(e['w'],e['bets'][k]) for e in g)
    return dict(c)
def diag(g):
    high=[e for e in g if e['pay']>=3000]
    return dict(n=len(g),high=len(high),allErrors={k:status(g,k) for k in ['tri','cap3']},
        highErrors={k:status(high,k) for k in ['tri','cap3','pairSpread','thirdSpread','triPairs','triThird']},
        bands={k:status([e for e in high if (e['pay']>=10000)==(k=='100x')],'tri') for k in ('30-100','100x')},
        withinTop2=sum(e['w'][2] in e['rank3'] for e in high),
        reverseAvailable=sum(e['w'][1]+e['w'][0] in e['pairs'] for e in high),
        directAvailable=sum(e['w'][:2] in e['pairs'] for e in high),
        funnel=dict(Counter(frontier(e['w'],e['pairs'],e['rank3'],e['priced']) for e in high if e['w'] not in e['slots']['tri'])),
        highByRank={str(i+1):sum(e['full5'][i]==e['w'] for e in high) for i in range(5)})
def change(g,k,ref):
    a=[e for e in g if set(e['bets'][k])!=set(e['bets'][ref])]
    add=[e for e in a if e['w'] in e['bets'][k] and e['w'] not in e['bets'][ref]]
    drop=[e for e in a if e['w'] not in e['bets'][k] and e['w'] in e['bets'][ref]]
    return [len(a),len(add),len(drop),sum(e['pay']>=3000 for e in add),sum(e['pay']>=3000 for e in drop),
        sum(e['cash'][k][3]-e['cash'][ref][3] for e in a)]
def bootstrap(rows,g,keys,axis):
    labs=sorted(set(e[axis] for e in rows));n=len(labs)
    rng=np.random.default_rng(291226)
    draws=((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n] if axis=='day' else rng.integers(n,size=(20000,n))
    weights=np.column_stack([(draws==i).sum(axis=1) for i in range(n)])
    assert weights.shape==(20000,n) and (weights.sum(axis=1)==n).all()
    cash=np.zeros((n,len(keys),4))
    for e in g:
        for j,k in enumerate(keys):
            r=e['cash'][k]
            cash[labs.index(e[axis]),j]+=[r[2],r[3]-r[2],int(r[4]>0),int(r[4]>=3000)]
    stake,gain,hits,high=(weights@cash[:,:,i] for i in range(4))
    out={};base=keys.index('cap3')
    for j,k in enumerate(keys):
        diff=gain[:,j]-gain[:,base];profit=cash[:,j,1]
        nz=stake[:,j]>0
        out[k]=dict(roi=quant(100+100*gain[nz,j]/stake[nz,j]),vsCap=quant(diff),
            vsPrior=quant(gain[:,j]-gain[:,keys.index('ref')]),hitsVsCap=quant(hits[:,j]-hits[:,base]),
            roughVsCap=quant(high[:,j]-high[:,base]),best=labs[int(profit.argmax())],
            noBest=int(profit.sum()-profit.max()),positive=int((profit>0).sum()))
    # Shared samples, recentered maximum over tested challengers, descriptive check for family selection.
    alt=[j for j,k in enumerate(keys) if k not in ('cap3','tri','protect','ref')]
    delta=gain[:,alt]-gain[:,[base]]
    point=cash[:,alt,1].sum(0)-cash[:,base,1].sum()
    peak=(delta-point).max(axis=1)
    out['family']=dict(variants=len(alt),bestObserved=int(point.max()),centeredMax95=quant(peak),
        fractionAtLeastObserved=round(float((peak>=point.max()).mean()),5))
    return out

def main():
    rows,g=snapshot()
    keys=list(g[0]['bets'])
    for tag,mask in [('all',lambda e:True),('early',lambda e:e['day']<'2026-12-15'),
      ('week1',lambda e:'2026-12-15'<=e['day']<='2026-12-21'),('week2',lambda e:e['day']>'2026-12-21'),
      ('current',lambda e:e['source']==CURRENT),('t8',lambda e:e['minute']==8)]:
        a=[e for e in g if mask(e)]
        emit('reason_'+tag,diag(a))
        emit('stats_'+tag,{k:stats(a,k) for k in keys})
        emit('versus_'+tag,{k:change(a,k,'cap3') for k in keys if k not in ('ref','protect')})
    for n in (1,2,3):
        a=[e for e in g if len(e['protect'])==n]
        emit('width_'+str(n),{k:stats(a,k) for k in keys})
    for field in ['day','v']:
        emit('paired_'+field,bootstrap(rows,g,keys,field))
        for key in keys:
            emit(field+'_'+key,{v:stats([e for e in g if e[field]==v],key) for v in sorted(set(e[field] for e in rows))})
    emit('complete',True)
if __name__=='__main__':main()
