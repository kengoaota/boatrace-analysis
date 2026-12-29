"""Treatment comparison following the fixed rules. Retain all eligible X20 rows."""
from datetime import datetime
from collections import Counter
import numpy as np
import x20_skip_model as model
from x20_skip_signal import report,compact,panel,incidence,digest
from x20_prefix_lab import emit

def stability(g):
    out={}
    for key in ['day','v']:
        values=sorted(set(e[key] for e in g))
        n=len(values)
        rng=np.random.default_rng(61229)
        mat=[]
        for s in values:
            r=compact([e for e in g if e[key]==s])
            a=r['skip'];b=r['normal']
            mat.append([a[0][0],a[0][1],b[0][0],b[0][1],-a[4],-a[6]])
        ix=((rng.integers(n,size=(10000,(n+2)//3,1))+np.arange(3))%n).reshape(10000,-1)[:,:n] if key=='day' else rng.integers(n,size=(10000,n))
        a,b,c,d,e,f=np.asarray(mat)[ix].sum(1).T
        ok=(a>0)&(c>0)
        def ci(x):return np.percentile(x,[2.5,50,97.5]).round(2).tolist() if len(x) else []
        out[key]=[ci(100*(b[ok]/a[ok]-d[ok]/c[ok])),ci(e),ci(f)]
    return out

def run(z):
    for e in z:
        e['features']=model.features(e['card'],e['risk'])
    for e in z:
        if e['features'] is not None:assert len(e['features'])==22
    scores={'rule':[],'card':[],'weather':[]}
    seen={}
    for d in sorted({x['day'] for x in z}):
        if d<'2026-12-15':continue
        cutoff=datetime.fromisoformat(d+'T00:00:00+09:00').timestamp()
        past=[e for e in z if e['features'] is not None and e['day']<d and e['settled'] and e['settled']<=cutoff]
        seen[d]=len(past)
        if len(past)<250:continue
        today=[e for e in z if e['day']==d]
        scores['rule'].extend(today)
        for k in ('card','weather'):
            m=model.fit(past,k=='weather')
            for e in today:
                scores[k].append(dict(e,risk=model.assign(e['risk'],e['card'],m)))
    emit('trainingSkip',seen)
    for k,group in scores.items():
        if not group:continue
        for name,sub in [('progressive',group),('current',[e for e in group if e['source']=='third_place_marginal_fallback']),('28',[e for e in group if e['day']=='2026-12-28'])]:
            a=report(sub)
            valid=[e for e in sub if e['risk']['status']!='unknown']
            if k!='rule' and valid:
                a['brier']=round(sum((e['risk']['prob']-int(e['pay']>=3000))**2 for e in valid)/len(valid),6)
                a['meanProb']=round(sum(e['risk']['prob'] for e in valid)/len(valid),5)
            a.pop('control',None)
            emit(k+'_'+name,a)
        emit('stable_'+k,stability(group))
        emit('days_'+k,{d:compact([e for e in group if e['day']==d]) for d in sorted(seen)})
        if k!='rule':
            emit('prob28_'+k,{e['k']:[e['risk']['prob'],e['risk']['status']] for e in group if e['day']=='2026-12-28'})
            emit('hash_'+k,{d:digest([e for e in group if e['day']==d]) for d in sorted(seen)})
    emit('stable_original',stability(z))
    # Freeze the fit on historical inputs only. Not used in the above replay.
    at=datetime.fromisoformat('2026-12-29T00:00:00+09:00').timestamp()
    past=[e for e in z if e['features'] is not None and e['settled'] and e['settled']<=at]
    if len(past)>=250:emit('freeze_skip',{k:model.fit(past,k=='weather') for k in ['card','weather']})
