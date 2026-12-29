"""Falsification of the 15x minimum-odds filter. All races are historical, none for approval."""
from collections import Counter,defaultdict
import numpy as np
import x20_skip_depth as lab
from x20_skip_depth import emit,quant
from x20_replay_cash import settle,summary
from x20_rough_forward import predict,evaluate,digest,CURRENT
from x20_rough_choice import market,candidates

def replay():
    before=lab.decisions
    def capture(obs,kind,pred,e):
        before(obs,kind,pred,e)
        if not e.get('ref'):return
        q=obs['od3'];pairs=obs['pairs'];third=obs['t']
        b=predict(q,pairs,third)
        e['alert15']=b
        if market(q) is None:return
        p=candidates(q,pairs,third,None)
        if not p:return
        e['low15']=min(q.values())
        e['rank3']=third
        pool=sorted((a for a in q if q[a]>=30),key=lambda a:(q[a],a))
        rev=lambda t:t[1]+t[0] in pairs
        e['panel']={k:v[:3] for k,v in p.items()}
        e['panel']['noThird']=sorted(pool,key=lambda t:not rev(t))[:3]
        e['panel']['pure']=sorted(pool,key=lambda t:(not rev(t),t[:2] in pairs,t[2] not in third))[:3]
        e['panel']['swap3']=[p['mirror'][i] for i in [0,1,3]]
        e['full5']=p['mirror']
        e['quoted']=[q[a] for a in e['full5']]
        assert e['pairs']==pairs
        if b['status']=='alert':assert b['picks']==e['panel']['mirror']
    lab.decisions=capture
    z=[]
    try:lab.prepare(z)
    finally:lab.decisions=before
    assert len(z)==2652 and {e['minute'] for e in z}=={8,5}
    return z

def cash(g,name):
    def get(e):
        if type(name)==int:return e['full5'][:name]
        if name in ('protect','K3','ref'):return e[name]
        return e['panel'][name]
    return [settle(e,get(e)) for e in g]

def assess(g,name):
    rows=cash(g,name);a=summary(rows)
    wins=sorted((r[4] for r in rows),reverse=True)
    return a+[sum(t>=3000 for t in wins),sum(t>=10000 for t in wins),
        *[round(100*(a[4]-sum(wins[:t]))/a[3],2) if a[3] else None for t in [1,5,10]]]

def stress(g,whole):
    measures=['mirror','joint','low','protect','ref']
    sums=np.array([[[r[2],r[3],r[4]>0,r[4]>=3000] for r in cash(g,m)] for m in measures],dtype=float).transpose(1,0,2)
    result={}
    for key in ['day','v']:
        labels=sorted(set(e[key] for e in whole))
        n=len(labels);groups=np.asarray([sums[[e[key]==t for e in g]].sum(0) for t in labels])
        rng=np.random.default_rng(305012)
        sample=((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n] if key=='day' else rng.integers(n,size=(20000,n))
        # Keep dates/venues with zero alerts in the calendar when sampling.
        draw=groups[sample].sum(axis=1)
        net=draw[:,:,1]-draw[:,:,0]
        keep=draw[:,0,0]>0
        profit=groups[:,0,1]-groups[:,0,0]
        best=int(profit.argmax());remain=groups[:,0,:].sum(axis=0)-groups[best,0]
        result[key]=dict(n=n,active=int((groups[:,0,0]>0).sum()),positive=int((profit>0).sum()),
            best=labels[best],without=[int(remain[1]-remain[0]),round(100*float(remain[1]/remain[0]),2) if remain[0] else None],
            roi=quant(100*draw[keep,0,1]/draw[keep,0,0]),net=quant(net[:,0]),drawsWithStake=int(keep.sum()),
            diff={m:quant(net[:,0]-net[:,i]) for i,m in enumerate(measures) if i})
    return result

def main():
    rows=replay()
    priced=[e for e in rows if 'panel' in e]
    groups={'all':rows,'earlier':[e for e in rows if e['day']<'2026-12-15'],
        'study':[e for e in rows if e['day']>='2026-12-15'],
        'current':[e for e in rows if e['source']==CURRENT]}
    for tag,whole in groups.items():
        g=[e for e in whole if e['alert15']['status']=='alert']
        views=[(e,e['alert15']) for e in whole]
        info=evaluate(views)
        assert info['picks']['amounts']==assess(g,'mirror')[:10]
        if tag=='study':
            assert info['alerts']==217 and info['rough']==135 and info['picks']['high']==19
            assert info['picks']['amounts'][:7]==[217,30,13.82,65100,119350,54250,183.33]
        emit('summary_'+tag,info)
        emit('stress_'+tag,stress(g,whole))
        emit('bench_'+tag,{str(m):assess(g,m) for m in [1,2,3,4,5,'low','joint','third','x20','noThird','pure','swap3','K3','protect','ref']})
        emit('bounds_'+tag,{str(v):assess([e for e in whole if e.get('low15',0)>=v],'mirror') for v in (12,13,14,14.5,15,15.5,16,17,18,20)})
        emit('byPrice_'+tag,{str(lo):assess([e for e in whole if lo<=e.get('low15',0)<hi],'mirror') for lo,hi in [(1,12),(12,15),(15,18),(18,20),(20,2000)]})
        emit('availability_'+tag,{str(t):assess([e for e in g if e['minute']==t],'mirror') for t in [8,5]})
        emit('sameRace_'+tag,{m:{lbl:assess([e for e in g if (e['w'] in e['panel']['mirror'],e['w'] in e[m])==state],'mirror') for lbl,state in
            [('onlyNew',(True,False)),('both',(True,True)),('onlyOld',(False,True))]} for m in ['protect','ref']})
        hits=Counter()
        for e in g:
            for i,t in enumerate(e['panel']['mirror']):
                state=('rev' if t[1]+t[0] in e['pairs'] else 'fallback')+('_direct' if t[:2] in e['pairs'] else '')+('_third' if t[2] in e['rank3'] else '')
                hits[state]+=1;hits[state+'_wins']+=int(t==e['w']);hits[state+'_high']+=int(t==e['w'] and e['pay']>=3000)
        emit('pattern_'+tag,dict(hits))
    emit('input_coverage',dict(priced=len(priced),usable=len(rows)))
    for f in ['day','v']:
        result={}
        for key in sorted(set(e[f] for e in rows)):
            w=[e for e in rows if e[f]==key];g=[e for e in w if e['alert15']['status']=='alert']
            result[key]=[len(w),sum('panel' in e for e in w),sum(e['pay']>=3000 for e in g),assess(g,3),assess(g,'protect')]
            if f=='day':result[key].append(digest([(e,e['alert15']) for e in w]))
        emit('by_'+f,result)
    emit('complete',True)
if __name__=='__main__':main()
