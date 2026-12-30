"""Historical parity and matched controls. Do not count exploration as prospective."""
from x20_trio_check import inputs
from x20_trio_history import READ,BEFORE,digest
from x20_pair_budget import prepare
from x20_stability_watch import pair_day,pair_forward
from x20_margin_watch import grade,summary,report
from x20_margin import emit
from x20_replay_cash import settle
from pathlib import Path
from itertools import groupby
import numpy as np

def control(g,within):
    rng=np.random.default_rng(20261230);N=20000
    total=np.zeros(N,dtype=int);hit=np.zeros(N,dtype=int);free=0
    key=lambda r:(r['day'],(r['old'][2]//100-1)//within)
    for k,group in groupby(sorted(g,key=key),key=key):
        b=[r for r in group if r['old'][2]>=200]
        cnt=sum(r['new'][2]<r['old'][2] for r in b)
        if not cnt:continue
        diff=np.array([r['last'][3]-r['last'][2] for r in b])
        lost=np.array([int(r['last'][4]>0) for r in b])
        if len(b)==cnt:
            total-=diff.sum();hit+=lost.sum();continue
        free+=cnt
        sample=rng.random((N,len(b))).argpartition(cnt,axis=1)[:,:cnt]
        total-=diff[sample].sum(axis=1);hit+=lost[sample].sum(axis=1)
    s=summary(g)
    obs=s['netChanges'][2];count=s['netChanges'][1]
    return dict(randomizable=free,observedNet=obs,lost=count,netCI=np.percentile(total,[2.5,50,97.5]).round(2).tolist(),
          lostCI=np.percentile(hit,[2.5,50,97.5]).tolist(),netAtLeast=float(np.mean(total>=obs)),both=float(np.mean((total>=obs)&(hit<=count))))
def main():
    data=inputs();prep=prepare(data)
    refunds=READ(Path('research/x20_refund_lanes_20261227.json'))
    for key,r in data.items():
        if key[0]<BEFORE:r['refund']=refunds.get('/'.join(key),'')
    allrows=[];pins={};shadow={}
    original=READ(Path('research/results/x20_stability_20261230.json'))
    for d in sorted(original['daily']):
        batch=[];size,h,b=pair_day(prep,data,d,batch)
        if d=='2026-12-29':assert h==original['validation']['hash']
        assert len(batch)==len(b)
        g,trace=grade(batch,data)
        assert not trace['unpriced'] and len(g)==len(b)
        for p,t,r in zip(batch,b,g,strict=True):
            assert t['new']==r['old']
            r['last']=settle(data[p[0]],p[4][-1:])
        assert summary(g)['mass80'][:10]==original['daily'][d]['mass80'][:10]
        pins[d]=trace;shadow[d]=batch;allrows.extend(g)
    ignored={}
    report(shadow,data,{},lambda k,v:ignored.update({k:v}))
    assert not ignored
    s=summary(allrows)
    assert s['candidate'][:7]==[2875,2335,81.22,2471900,1990510,-481390,80.53]
    assert s['cuts']==704 and s['profitable']==738
    e=batch[0]
    assert grade([e],{e[0]:dict(data[e[0]],pay2=None)})[0]==[]
    assert grade([e],{e[0]:dict(data[e[0]],w='')})[0]==[]
    emit('reproduced',s);emit('hashes',pins)
    removed=[r['last'] for r in allrows if r['old'][2]>r['new'][2]]
    from x20_trio_history import describe
    emit('removed',describe(removed))
    for tag,g in [('proxy',[r for r in allrows if r['book']=='three']),('all',allrows)]:
        for n in (1,3):emit('match_'+tag+str(n),control(g,n))
    emit('complete',True)
if __name__=='__main__':main()
