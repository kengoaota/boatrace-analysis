"""Compare probability mass per race vs an equal marginal coverage requirement.
No pass/fail based on this historical sample. No outcome or final odds in choose().
"""
from collections import Counter
from datetime import datetime
from itertools import groupby
from pathlib import Path
import numpy as np
from x20_pair_probability import S,design,posterior,distribution,arrange,CURRENT
from x20_trio_history import digest,settle,describe,resample,emit,BEFORE,READ
from x20_trio_check import inputs
from x20_replay_cash import check_cash

LOCK={"2026-12-09":"e98d803ee11cbf19dfd9e8129e123460813e4150e8e9be4eb0ee51ffcce75cb2","2026-12-10":"4986666a6ae3888da3cb20785310ae717faddda4cc24ac1a9a3131038d8e3bee","2026-12-11":"c2f3d3c143645df017f2232748e0b817908f661ce8ad4e906f17bd4599ca6da6","2026-12-12":"33315b498a3913639ad35413deea127e95aabd5e127e2ccd30629539ee3d7384","2026-12-13":"7f1d500c85bffe0afe6ac0602efd99af2c9f2af140675cb02c16b405bceb2e12","2026-12-14":"2320120d7c27f1dcad2c76c5d330ca3a70e168bc535e205282767f8bd86705c6","2026-12-15":"c31484a7255716026efd874e951ffecebc7bcf0a57be8a6c1ae9792d01b589b1","2026-12-16":"4bebd5b8644b36524697baca120de9c2012ee3b9d61a0f660e757a9d4ff72059","2026-12-17":"975882c36f2db0f553cd522db45bbed920cd985d611f4f4fd9200d1c0ba58c8f","2026-12-18":"33edf47586e75cf7b8b765fc888c4b52591a91d610cd88d6e3f9c52c4830c7ef","2026-12-19":"ee7540c0542f06a28c5cd842624681e554820ede3ee2854945f245bbd0cecf63","2026-12-20":"13dfda6b99cb4a94e5026fff4f15b471facecdf645530eaf1703c88f4d83367b","2026-12-21":"4f5cafb8bc48404d3a7ede58f0cba194c4d974fd466070d6564551fd1b0e820a","2026-12-22":"bb88306d2b191650016cc7559d5c9a59ccd61b3566a00861169c21a63220f033","2026-12-23":"892962ba62ab3370ec8e13931694bf8caeb15c54f1026f912ffddfb1fb8fdded","2026-12-24":"6676a20dfda32c3179fc205aa9bd93b294d34e1d554057c8cbb58aa83575c4f2","2026-12-25":"b78e9c0f50bb13a87626c9eeca5d0d60243d417342de4e5b01d97523d950758c","2026-12-26":"9a7302f3835f721aca1ebc9472ffb4e4aef602fa463b1b0d018a04990bc67e1e","2026-12-27":"b8eaa7e0793a00e7f8040725341f41f548a1876cbde3bb2463ba7fecf2249536","2026-12-28":"37b99460f924586071d1ff29faffbc80c13c3593df284e874faa83fef02d23b5","2026-12-29":"ecef0b7fe2564725c38e7b7f8ec131720af0306e8bcf5d2808bad171402b114f"}
ARMS='fit10 mass80 equalOdds marginal value minimum'.split()
def prepare(rows):
    features=[]
    for key,r in sorted(rows.items()):
        minute=next((m for m in (8,5) if r['windows'][str(m)].get('pairs')),None)
        if minute is None:continue
        obs=r['windows'][str(minute)]
        assert obs['decision']==r['cut']-60*minute
        X,market,book=design(obs)
        features.append(dict(key=key,day=key[0],v=r['v'],minute=minute,source=obs.get('mode'),
                     x=obs['pairs'],X=X,book=book,market=market))
    return features

def fit(history,rows,d,shape):
    start=datetime.fromisoformat(d+'T00:00:00+09:00').timestamp()
    train=[e for e in history if e['day']<d and rows[e['key']]['settled'] and rows[e['key']]['settled']<start]
    assert all(rows[e['key']]['settled']>rows[e['key']]['cut'] for e in train)
    X=np.stack([e['X'] for e in train]) if train else np.empty((0,*shape))
    labels=np.asarray([S.index(rows[e['key']]['w'][:2]) for e in train],dtype=int)
    return posterior(X,labels,True),len(train)
def priorities(prob,market):
    # Normalized inverse prices proxy stake share, not a forecast of final payout.
    # The shrinkage and clipping bound the effect of heavy-tail estimates.
    ratios={p:(prob[p]/market[p] if market else 1.) for p in S}
    expense={p:min(.5,max(.125,1-.75*(.5+.5*ratios[p]))) for p in S}
    return {'marginal':prob,'value':{p:prob[p]/expense[p] for p in S}},expense
def level(archive):
    if len(archive)<300:return {}
    cuts={}
    for name in ('marginal','value'):
        sorted_entries=sorted((pair for d in archive for pair in d[name]),reverse=True)
        need=.82*len(archive);total=0
        for threshold,p in sorted_entries:
            total+=p
            if total>=need:
                cuts[name]=threshold
                break
    return cuts
def choose(prob,market,orig,cuts):
    old=arrange(prob,market,orig)
    rank=sorted(S,key=lambda t:(-prob[t],t))
    scores,cost=priorities(prob,market)
    out={m:old[m] for m in ('fit10','mass80')}
    out['equalOdds']=[t for t in rank if prob[t]>=1/30] or rank[:1]
    for name in ('marginal','value'):
        if name in cuts:out[name]=[t for t in rank if scores[name][t]>=cuts[name]] or rank[:1]
        else:out[name]=old['mass80']
    # Greedy cost-aware ranking with at least 80% fitted mass on every race.
    active=[];s=0
    for t in sorted(S,key=lambda t:(-scores['value'][t],t)):
        active.append(t);s+=prob[t]
        if s>=.80:break
    out['minimum']=active
    assert all(0<len(v)==len(set(v))<=30 for v in out.values())
    record={name:[(scores[name][t],prob[t]) for t in S] for name in scores}
    return old,out,record
def calc(rows):
    prior=[];finished=[];history=[];meta={}
    for d,group in groupby(prepare(rows),key=lambda e:e['day']):
        g=list(group)
        if d>='2026-12-09':
            w,size=fit(prior,rows,d,g[0]['X'].shape)
            cuts=level(history)
            before=[]
            for e in g:
                prob=distribution(e['X'],w)
                orig,out,trace=choose(prob,e['market'],e['x'],cuts)
                history.append(trace)
                before.append([e['key'],e['minute'],orig])
                e['tickets']=out
                e['mass']={m:sum(prob[t] for t in picks) for m,picks in out.items()}
            if d in LOCK:assert digest(before)==LOCK[d]
            meta[d]=dict(n=len(g),train=size,cuts=cuts,
                sha=digest([[p['key'],p['minute'],p['tickets']] for p in g]))
            finished.extend(g)
        prior.extend(g)
    return finished,meta
def stats(g):
    out={}
    for m in ARMS:
        s=describe([e['cash'][m] for e in g])
        nums=[len(e['tickets'][m]) for e in g]
        out[m]=dict(scores=s,mean=round(np.mean(nums),3),limits=[min(nums),max(nums)],
           expectedHit=round(100*np.mean([e['mass'][m] for e in g]),2),passBoth=bool(s[1]*5>=4*s[0] and s[4]>=s[3]))
    return out

def main():
    assert check_cash()
    rows=inputs()
    z,meta=calc(rows)
    assert sorted(meta)==sorted(LOCK) and len(z)==2875
    emit('frozen',meta)
    old=READ(Path('research/x20_refund_lanes_20261227.json'))
    for e in z:
        r=rows[e['key']]
        refund=old.get('/'.join(e['key']),'') if e['day']<BEFORE else r.get('refund','')
        assert not set(refund).intersection(r['w'])
        e['cash']={m:settle(dict(r,refund=refund),t) for m,t in e['tickets'].items()}
    assert describe([e['cash']['mass80'] for e in z])==[2875,2353,81.84,2542300,2025240,-517060,79.66,78.05,21,24500,78.99,77.42,76.12]
    current=[e for e in z if e['source']==CURRENT]
    for tag,g in [('all',z),('current',current),('early',[e for e in z if e['day']<BEFORE]),
        ('last2',[e for e in z if e['day']>=BEFORE]),('day29',[e for e in z if e['day']=='2026-12-29']),
        ('afterStartup',[e for e in z if meta[e['day']]['cuts']]),('direct',[e for e in z if e['book']=='two'])]:
        emit('budget_'+tag,stats(g))
        if tag in ('all','current'):resample(g,ARMS,False,'mass80','budget_'+tag)
    for f in ('day','v'):
        for k in sorted({e[f] for e in z}):
            g=[e for e in z if e[f]==k]
            emit(f+'_'+k,{m:describe([e['cash'][m] for e in g]) for m in ARMS})
    emit('complete',True)
if __name__=='__main__':main()
