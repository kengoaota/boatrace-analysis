"""Validate production controls and added shadow reports independently on frozen archives."""
from itertools import groupby,combinations
from collections import defaultdict
from pathlib import Path
import numpy as np
from x20_stability_watch import pair_day
from x20_rescue_watch import spread,settle_day,summary,forward,report
from x20_trio_history import READ,BEFORE,records,digest,settle,describe
from x20_trio_check import inputs
from x20_pair_budget import prepare,fit,distribution
from x20_trio_gate import choose
from x20_spread_guard import score

def compare_draw(alts,observed,free):
    # Each row is one matched simulation, columns are change in net and hits.
    net,hits=alts.T
    return dict(randomizable=free,net=observed[0],hits=observed[1],
        netCI=np.percentile(net,[2.5,50,97.5]).round(2).tolist(),hitCI=np.percentile(hits,[2.5,50,97.5]).round(2).tolist(),
        netAsGood=float(np.mean(net>=observed[0])),jointAsGood=float(np.mean((net>=observed[0])&(hits>=observed[1]))))
def controls_pair(items,rng,n):
    total=np.zeros((n,2),dtype=int);free=0
    for options in items:
        free+=int(len(options)>1)
        total+=np.asarray(options)[rng.integers(len(options),size=n)]
    return compare_draw(total,[51000,-19],free)
def controls_mix(groups,rng,n):
    total=np.zeros((n,2),dtype=int);free=0
    for items in groups.values():
        count=sum(x[0] for x in items)
        if not count:continue
        vals=np.array([x[1] for x in items],dtype=int)
        if count==len(items):total+=vals.sum(axis=0);continue
        free+=count
        ix=rng.random((n,len(items))).argpartition(count,axis=1)[:,:count]
        total+=vals[ix].sum(axis=1)
    return compare_draw(total,[4450,17],free)
def stress(group):
    result={};rng=np.random.default_rng(20261230)
    for axis in ('day','v'):
        keys=sorted({r[axis] for r in group});n=len(keys)
        a=rng.integers(n,size=(20000,n)) if axis=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        def tot(x):
            s=summary([r for r in group if r[axis]==x])
            t=s['new']
            return [t[0],t[1],t[3],t[4],s['vsPrior'][2],s['vsReference'][2]]
        mat=np.array([tot(x) for x in keys])
        races,h,s,g,delta,base=mat[a].sum(axis=1).T
        ci=lambda x:np.percentile(x,[2.5,97.5]).round(2).tolist()
        result[axis]=dict(hit=ci(100*h/races),roi=ci(100*g/s),delta=ci(delta),vsReference=ci(base),
          sensitivity60=np.percentile(delta,[2.5/60,100-2.5/60]).round(2).tolist(),
          omitBest=int((mat[:,3]-mat[:,2]).sum()-(mat[:,3]-mat[:,2]).max()))
    return result
def verify(emit):
    raw=inputs();prep=prepare(raw)
    refs=READ(Path('research/results/x20_stability_20261230.json'))
    refunds=READ(Path('research/x20_refund_lanes_20261227.json'))
    for key,r in raw.items():
        if key[0]<BEFORE:r['refund']=refunds.get('/'.join(key),'')
    grouped=defaultdict(list);picks={};trials=[];lookup={}
    for r in records():
        k=r['day'],r['k']
        e=dict(r,ref=r['t']['ref'][0],protect=r['t']['protect'][0],source=r['src'])
        plans=e['t'] if e['alert'] else {}
        obs=raw[k]['windows'][str(e['minute'])]
        arm=choose(plans,obs['od3'])[0] if plans else 'paired'
        trials.append((e,plans,arm));lookup[k]=e
        grouped[k[0]].append(spread(e,plans,arm,obs))
    pz=[];mz=[];cuts=[];matched=defaultdict(list);dayhash={}
    for d in sorted(grouped):
        old=[];sparse=[]
        size,h,graded=pair_day(prep,raw,d,old,sparse)
        if d=='2026-12-29':assert h==refs['validation']['hash']
        picks[d]=sparse
        assert all(t[4:]==[s['base'],s['old']] for t,s in zip(old,sparse,strict=True))
        p,ph=settle_day(sparse,raw,False)
        m,mh=settle_day(grouped[d],lookup,True)
        assert not ph['missing'] and not mh['missing']
        assert describe([e['base'] for e in p])==refs['daily'][d]['mass80']
        assert describe([e['old'] for e in m])==refs['daily'][d]['joint']
        assert digest(sorted([[s['key'][1],s['minute'],s['alert'],s['old']] for s in grouped[d]]))==refs['daily'][d]['hash']['spread']
        pz.extend(p);mz.extend(m);dayhash[d]=dict(pair=ph,mix=mh)
        examples=[e for e in prep if e['day']==d]
        w,_=fit(prep,raw,d,examples[0]['X'].shape)
        for rec,entry in zip(sparse,examples,strict=True):
            count=len(rec['old'])-len(rec['new'])
            if not count:continue
            pr=distribution(entry['X'],w)
            elig=[t for t in rec['old'][1:] if pr[t]<=1/30]
            assert set(rec['old'])-set(rec['new'])<=set(elig)
            options=[]
            for rem in combinations(elig,count):
                s=settle(raw[rec['key']],list(rem))
                options.append((s[2]-s[3],-int(s[4]>0)))
            cuts.append(options)
        for rec in grouped[d]:
            a,u,c=rec['old'];chosen=rec['new']!=rec['old']
            elig=[i for i,t in enumerate(a) if t[:2] not in c]
            if not elig:
                assert not chosen
                continue
            r=lookup[rec['key']]
            i=next((j for j in elig if a[:j]+a[j+1:]==rec['new'][0]),elig[0])
            z=(a[:i]+a[i+1:],u,c+[a[i][:2]])
            if chosen:assert z==rec['new']
            before=score(r,rec['old']);after=score(r,z)
            tier=d,len(a),len(u),len(c),rec['alert'],i
            matched[tier].append((chosen,(after[3]-before[3],int(after[4]>0)-int(before[4]>0))))
    assert not report(picks,raw,False,lambda *a: (_ for _ in ()).throw(AssertionError(a)))
    assert not forward(trials,raw,lambda *a: (_ for _ in ()).throw(AssertionError(a)))
    x=grouped[d][0];y=picks[d][0]
    assert not settle_day([x],{x['key']:dict(lookup[x['key']],pay2=None)},True)[0]
    assert not settle_day([y],{y['key']:dict(raw[y['key']],w='')},False)[0]
    assert summary(mz)['new'][:7]==[2868,433,15.10,420300,622700,202400,148.16]
    assert summary(pz)['new'][:7]==[2875,2316,80.56,2371300,1940910,-430390,81.85]
    for tag,rows in [('mixed',mz),('exacta',pz)]:
        emit('final_'+tag,summary(rows));emit('stress_'+tag,stress(rows))
        emit('changed_'+tag,summary([r for r in rows if r['changed']]))
    emit('highActualWins',dict(added=sum(t['new'][4]>=3000 and t['old'][4]==0 for t in mz),
        downgraded=sum(t['old'][4]>=3000 and t['new'][4]<3000 for t in mz),
        maxAdded=max(t['new'][4] for t in mz if t['old'][4]==0)))
    rng=np.random.default_rng(20261230)
    emit('controlMix',controls_mix(matched,rng,20000));emit('controlPair',controls_pair(cuts,rng,20000))
    emit('checkDailyPins',dayhash)
