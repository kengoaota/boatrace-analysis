from x20_margin_rules import alternatives
from x20_pair_budget import prepare,fit,distribution,arrange,LOCK
from x20_trio_history import describe,settle,digest,READ,BEFORE,CURRENT
from x20_trio_check import inputs
from x20_stability_watch import compare
import numpy as np,json
from pathlib import Path
from itertools import groupby
def emit(k,v): print('REP',k,json.dumps(v,separators=(',',':'),allow_nan=False),flush=True)
def replay():
    rows=inputs();prepared=prepare(rows)
    refunds=READ(Path('research/x20_refund_lanes_20261227.json'))
    out=[];pins={}
    for d,group in groupby(prepared,key=lambda e:e['day']):
        if d not in LOCK:continue
        g=list(group);w,n=fit(prepared,rows,d,g[0]['X'].shape)
        checks=[];pred=[]
        for p in g:
            prob=distribution(p['X'],w)
            f=arrange(prob,p['market'],p['x'])
            checks.append([p['key'],p['minute'],f])
            b=f['mass80'];a=alternatives(b,p['book'],prob,p['market'])
            assert all(v and len(v)==len(set(v)) and set(v)<=set(b) and len(v)>=len(b)-1 for v in a.values())
            pred.append([p['key'],p['minute'],a])
        assert digest(checks)==LOCK[d]
        cash=[]
        for p,(key,t,a) in zip(g,pred,strict=True):
            r=rows[key]
            refund=refunds.get('/'.join(key),'') if d<BEFORE else r.get('refund','')
            r=dict(r,refund=refund)
            payments={m:settle(r,v) for m,v in a.items()}
            cash.append([key,payments])
            out.append(dict(day=d,v=p['v'],minute=t,current=p['source']==CURRENT,refund=bool(refund),book=p['book'],
                points=len(a['mass']),cash=payments,last=settle(r,a['mass'][-1:])))
        pins[d]=dict(n=n,pred=digest(pred),cash=digest(cash))
    emit('pins',pins)
    return out

def compact(g):
    if not g:return {}
    def one(m):
        rows=[r['cash'][m] for r in g];base=[r['cash']['mass'] for r in g]
        return [describe(rows),compare(rows,base),sum(r[3]>r[2] for r in rows),sum(0<r[4] and r[3]<r[2] for r in rows)]
    return {m:one(m) for m in g[0]['cash']}

def stress(g,axis):
    rng=np.random.default_rng(20261230)
    keys=sorted({r[axis] for r in g});n=len(keys)
    idx=rng.integers(n,size=(20000,n)) if axis=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
    W=np.column_stack([(idx==i).sum(1) for i in range(n)])
    ans={};ci=lambda x:np.percentile(x,[2.5,97.5]).round(2).tolist()
    for m in g[0]['cash']:
        def totals(sub):
            t=[r['cash'][m] for r in sub];b=[r['cash']['mass'] for r in sub]
            return [len(sub),sum(r[4]>0 for r in t),sum(r[2] for r in t),sum(r[3] for r in t),sum(r[3]-r[2] for r in b)]
        mat=np.array([totals([r for r in g if r[axis]==k]) for k in keys])
        races,h,s,p,old=(W@mat).T
        delta=p-s-old
        ans[m]=dict(hit=ci(100*h/races),roi=ci(100*p/s),netDelta=ci(delta),
            deltaBonferroni=np.percentile(delta,[2.5/14,100-2.5/14]).round(2).tolist())
    return ans

def placebo(g):
    # Drop the last point on exactly the same number of events per day
    # and size bin. Does the choice of book improve net relative to random cuts?
    rng=np.random.default_rng(20261230);N=20000
    total=np.zeros(N,dtype=int);hit=np.zeros(N,dtype=int);free=0
    key=lambda r:(r['day'],(r['points']-1)//3)
    for k,group in groupby(sorted(g,key=key),key=key):
        b=[r for r in group if r['points']>=2]
        cnt=sum(r['book']=='three' for r in b)
        if not cnt:continue
        diff=np.array([r['last'][3]-r['last'][2] for r in b])
        lost=np.array([int(r['last'][4]>0) for r in b])
        if len(b)==cnt:
            total-=diff.sum();hit+=lost.sum();continue
        free+=cnt
        sample=rng.random((N,len(b))).argpartition(cnt,axis=1)[:,:cnt]
        total-=diff[sample].sum(axis=1);hit+=lost[sample].sum(axis=1)
    obs=sum(r['last'][2]-r['last'][3] for r in g if r['book']=='three')
    count=sum(r['last'][4]>0 for r in g if r['book']=='three')
    return dict(randomizable=free,observedNet=obs,lost=count,netCI=np.percentile(total,[2.5,50,97.5]).tolist(),
          lostCI=np.percentile(hit,[2.5,50,97.5]).tolist(),netAtLeast=float(np.mean(total>=obs)),both=float(np.mean((total>=obs)&(hit<=count))))

def main():
    g=replay()
    for label,group in [('all',g),('current',[r for r in g if r['current']]),('proxy',[r for r in g if r['book']=='three']),
       ('latest',[r for r in g if r['day']>=BEFORE]),('clean',[r for r in g if not r['refund'] and r['minute']==8])]:
        emit(label,compact(group))
        if label in ('all','proxy','current'):
            for axis in ('day','v'):emit('ci_'+label+'_'+axis,stress(group,axis))
    for axis in ['day','v']:
        for k in sorted({e[axis] for e in g}):
            emit(axis+'_'+k,compact([r for r in g if r[axis]==k]))
    assert compact(g)['mass'][0][:7]==[2875,2353,81.84,2542300,2025240,-517060,79.66]
    assert compact(g)['proxy'][0][:7]==[2875,2305,80.17,2419600,1949650,-469950,80.58]
    emit('placebo',placebo(g))
    emit('complete',True)
if __name__=='__main__':main()
