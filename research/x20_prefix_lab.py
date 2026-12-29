"""Historical comparisons only. Pre-cutoff decision snapshots and frozen selection."""
from collections import Counter,defaultdict
from pathlib import Path
import json, gzip, hashlib
import numpy as np
import x20_forward_loop as f
from x20_prefix_methods import propose, NAMES
from x20_replay_cash import summary, settle, check_cash
w=f.w
emit=f.emit
day='2026-12-28'
def candidate(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if not e.get('ref'):return
    q=propose(e['K3'],e['ref'],e['extra'],e['pairs'],obs['ax'],pred[2],pred[1],obs['od3'],obs['od2'])
    e.update(q)
    e['experiments']=list(q)
    e['book30']=bool(obs['od3'])
    e['pairUnion']=list(dict.fromkeys(e['pairs']+e['trained2']))
    # Exacta controls of equal size. No third-place picks used in scoring.
    rank=sorted(pred[1],key=lambda p:(-pred[1][p],p))
    e['m10']=rank[:10]
    e['x10']=list(dict.fromkeys(e['pairs']+rank))[:10]
    e['r10']=list(dict.fromkeys(e['trained2']+[p[::-1] for p in e['trained2']]+rank))[:10]
    e['v10']=rank[:5]+sorted(rank[5:15],key=lambda p:(-pred[1][p]*(obs['od2'] or {}).get(p,1)**.5,p))[:5]
    assert all(len(set(e[m]))==10 for m in ('m10','x10','r10','v10'))
def prepare():
    assert w.checks() and check_cash()
    rows=w.get_rows()
    report=json.loads(Path('research/results/x20_forward_daily_20261228.json').read_text())
    manifest=json.loads(Path('forward-manifest.json').read_text())
    assert list(manifest)==[day]
    data=Path(manifest[day]['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==report['sha']
    rows+=json.loads(gzip.decompress(data))
    assert len(rows)==len({(r['day'],r['k']) for r in rows})==4370
    assert all(r['day']<=day and (not r['settled'] or r['settled']>r['cut']) for r in rows)
    w.choose_challengers=candidate;w.MINUTES=(8,7,5)
    out=w.replay(sorted(rows,key=lambda r:r['cut']))
    z=f.freeze(out,'ref')
    old=json.loads(Path('research/x20_refund_lanes_20261227.json').read_text())
    today={r['k']:r['refund'] for r in rows if r['day']==day}
    for e in z:
        e['refund']=today[e['k']] if e['day']==day else old.get(e['day']+'/'+e['k'],'')
        assert not set(e['w']).intersection(e['refund'])
    assert f.sums(z,['K3'])['K3']==[2652,326,12.29,306300,412150,105850,134.56,119.32,20,3300]

    groups={'all':z,'old':[e for e in z if e['day']<day],'28':[e for e in z if e['day']==day],
        'current':[e for e in z if e['source']==w.FALLBACK],
        'early':[e for e in z if e['day']<'2026-12-21'],'late':[e for e in z if '2026-12-21'<=e['day']<day],
        'priorFormat':[e for e in z if e['source']==w.FALLBACK and e['day']<day]}
    assert f.sums(groups['28'],f.WATCH)==report['watch_'+day]
    assert f.sums(z,['add_prior'])['add_prior']==[2652,341,12.86,369700,489190,119490,132.32,114.63,20,3900]
    assert f.sums(groups['current'],['K3'])['K3']==[510,62,12.16,58100,65270,7170,112.34,71.64,5,300]
    assert all(len(e['K3'])==len(e[m]) for e in z for m in e['experiments'] if m.startswith(('sub_','keep3_')))
    assert all(len(e['add_prior'])==len(e[m]) for e in z for m in e['experiments'] if m.startswith('add_'))
    emit('coverage',dict(schedule=4416,settled=len(rows),races=len(z),days=len(set(e['day'] for e in z)),
        venues=len(set(e['v'] for e in z)),t8=sum(e['minute']==8 for e in z),od3=sum(e['book30'] for e in z),
        withExtra=sum(bool(e['extra']) for e in z),plus=sum(e['add_prior']!=e['K3'] for e in z),
        sub=sum(e['sub_prior']!=e['K3'] for e in z)))
    return groups
def diagnosis(g):
    def mark(e):
        win=e['w'];p=win[:2];a=e['K3'];b=[t[:2] for t in a]
        return dict(first=any(t[0]==win[0] for t in b),second=any(t[1]==win[1] for t in b),
          third=any(t[2]==win[2] for t in a),prefix=p in b,hit=win in a,
          reversedOnly=(p not in b and p[::-1] in b),x5=p in e['pairs'],trained5=p in e['trained2'],
          both=p in e['pairs'] and p in e['trained2'],either=p in e['pairUnion'],old=p in [t[:2] for t in e['ref']],
          model10=p in e['m10'],swap12Exact=(win not in a and p[::-1]+win[2] in a),
          thirdAlone=(win not in a and p in b),
          firstAlone=win not in a and any(t[1:]==win[1:] for t in a),
          secondAlone=win not in a and any(t[::2]==win[::2] for t in a))
    return {'n':len(g),**{k:sum(x[k] for x in map(mark,g)) for k in mark(g[0])}} if g else {'n':0}
def metrics(g,m,verbose=False):
    bets=[settle(e,e[m]) for e in g];s=summary(bets)
    top=sum(sorted((r[4] for r in bets),reverse=True)[:10])
    high=[e for e in g if e['pay']>=3000]
    a=s+[round(100*(s[4]-top)/s[3],2),sum(any(t[:2]==e['w'][:2] for t in e[m]) for e in high),sum(e['w'] in e[m] for e in high)]
    if not verbose:return a
    def diff(i,j):return summary([settle(e,list(set(e[i])-set(e[j]))) for e in g])
    add=diff(m,'K3');drop=diff('K3',m)
    assert add[5]-drop[5]==s[5]-sum(r[3]-r[2] for r in [settle(e,e['K3']) for e in g])
    return dict(score=a,changed=sum(e[m]!=e['K3'] for e in g),added=add,lost=drop)
def robust(g,ms,baseline):
    rng=np.random.default_rng(261229)
    mats=[]
    for key in ['day','v']:
        values=sorted({e[key] for e in g})
        n=len(values)
        rngs=((rng.integers(n,size=(12000,(n+2)//3,1))+np.arange(3))%n).reshape(12000,-1)[:,:n] if key=='day' else rng.integers(n,size=(12000,n))
        idx={k:i for i,k in enumerate(values)}
        groups=np.asarray([idx[e[key]] for e in g])
        mats.append((rngs,groups))
    results={}
    for m in ms:
        a=np.array([settle(e,e[m])[2:4] for e in g],dtype=int)
        b=np.array([settle(e,e[baseline])[2:4] for e in g],dtype=int)
        net=a[:,1]-a[:,0]
        gain=net-(b[:,1]-b[:,0])
        data=[]
        for ii,labels in mats:
            def sums(x):return np.bincount(labels,weights=x)
            s,t,d=sums(a[:,0]),sums(net),sums(gain)
            def ci(x):return np.percentile(x,[2.5,97.5]).round(2).tolist()
            data.append([ci(100+100*t[ii].sum(1)/s[ii].sum(1)),ci(d[ii].sum(1)),int(t.sum()-t.max()),int(d.sum()-d.max()),int((d>0).sum()),len(s)])
        results[m]=data
    return results
def main():
    groups=prepare()
    z=groups['all']
    ms=['ref','K','K3']+z[0]['experiments']
    for tag,g in groups.items():
        emit('miss_'+tag,{k:diagnosis([e for e in g if lo<=e['pay']<hi]) for k,lo,hi in [('low',0,1001),('mid',1001,3000),('high',3000,10**8)]})
        emit('two_'+tag,f.sums(g,['m10','x10','r10','v10','pairUnion','pairs','trained2']))
        for family in ['base','add_','sub_','keep3_','gate_']:
            matches=[m for m in ms if (m in ['ref','K','K3'] if family=='base' else m.startswith(family))]
            emit(tag+'_'+family,{m:metrics(g,m,tag in ['all','current']) for m in matches})
    for tag in ['all','current']:
        for baseline in ['K3','ref']:
            emit('rob_'+tag+'_'+baseline,robust(groups[tag],ms,baseline))
    for field in ['day','v']:
        for val in sorted({e[field] for e in z}):
            group=[e for e in z if e[field]==val]
            emit(field+'_'+val,{m:metrics(group,m) for m in ms})
    emit('complete',True)
if __name__=='__main__':main()
