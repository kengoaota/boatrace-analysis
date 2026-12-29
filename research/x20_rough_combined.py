"""Do the reversals replicate what the existing tickets already buy?
The frozen 15x threshold and the original watch lists remain unchanged."""
import numpy as np
from collections import Counter
from x20_rough_stress import replay,quant,emit
from x20_rough_forward import CURRENT,report as side_report
from x20_rough_mix import mix,metrics,NAMES,stats
from x20_replay_cash import settle

def summarize(items):
    return {n:metrics([settle(e,q[n]) for e,q in items]) for n in NAMES}
def analyze(pool,items):
    if not items:return {}
    y=np.array([[[r[2],r[3]] for n in NAMES for r in [settle(e,q[n])]] for e,q in items],float)
    out={}
    for axis in ['day','v']:
        labels=sorted({e[axis] for e in pool})
        n=len(labels);mat=np.array([y[[e[axis]==t for e,q in items]].sum(axis=0) for t in labels])
        rng=np.random.default_rng(260931)
        sample=((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n] if axis=='day' else rng.integers(n,size=(20000,n))
        draws=mat[sample].sum(1)
        net=draws[:,:,1]-draws[:,:,0]
        out[axis]={}
        for j,name in enumerate(NAMES):
            good=draws[:,j,0]>0
            g=mat[:,j,1]-mat[:,j,0]
            out[axis][name]=dict(roi=quant(100*draws[good,j,1]/draws[good,j,0]),
                vsProtect=quant(net[:,j]-net[:,0]),vsPrevious=quant(net[:,j]-net[:,-1]),
                best=labels[int(g.argmax())],withoutBest=int(g.sum()-g.max()),positive=int((g>0).sum()))
    return out
def main():
    rows=replay()
    for tag,whole in [('all',rows),('earlier',[e for e in rows if e['day']<'2026-12-15']),
      ('study',[e for e in rows if e['day']>='2026-12-15']),('current',[e for e in rows if e['source']==CURRENT])]:
        alerts=[];full=[]
        for e in whole:
            b=e['alert15']
            if b['status']=='alert':
                q=mix(e['protect'],b['picks'],e['ref'])
                alerts.append((e,q))
            else:q={k:e['ref'] if k=='ref' else e['protect'] for k in NAMES}
            full.append((e,q))
        s=stats(alerts)
        if tag=='all':
            assert s['tri'][:7]==[295,37,12.54,88500,150090,61590,169.59]
            assert s['stack'][1]==61 and s['stack'][10]==28
        emit('alert_'+tag,s)
        emit('all_'+tag,summarize(full))
        emit('stress_alert_'+tag,analyze(whole,alerts))
        emit('stress_all_'+tag,analyze(whole,full))
        emit('overlap_'+tag,dict(Counter(len(q['protect'])+3-len(q['stack']) for e,q in alerts)))
        emit('increment_'+tag,metrics([settle(e,q['stack'][len(q['protect']):]) for e,q in alerts if len(q['stack'])>len(q['protect'])]))
        emit('width_'+tag,{k:dict(Counter(len(q[k]) for e,q in alerts)) for k in NAMES})
        if tag=='all':
            for axis in ['day','v']:
                emit('results_'+axis,{t:{k:y for k,y in stats([(e,q) for e,q in alerts if e[axis]==t]).items() if k in ['stack','cap3','last3']} for t in sorted({e[axis] for e in whole})})
    emit('complete',True)
if __name__=='__main__':main()
