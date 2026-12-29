"""Counterchecks after exploratory threshold review. Never use this replay to approve a method."""
from datetime import datetime
import numpy as np
import x20_skip_depth as audit
from x20_skip_depth import brief,block,emit,bootstrap,evaluation,placebo,sensitivity,incidence
import x20_skip_model as model

def fit_on(g,mode):
    def features(e):
        if mode=='market':return [e['tail15']]
        return e['features']+[e['tail15']]
    return model.fit([{'features':features(e),'pay':e['pay']} for e in g],True)
def val(e,params):
    m=e['tail15'];x=e['features']
    return [model.probability(params[0],[m]),model.probability(params[1],x+[m]),model.probability(params[2],x)]

def describe(g,key):
    a=[e for e in g if e['signals'][key]]
    b=[e for e in g if not e['signals'][key]]
    return dict(skipped=block(a),kept=block(b))
def compare(g,key):
    x=np.array([[int(e['signals'][key]),int(e['signals'][key])*e['rough'],
       *[int(e['signals'][key])*(e[m+'_row'][2]-e[m+'_row'][3]) for m in audit.METHODS]] for e in g])
    out={}
    for label in ('day','v'):
        groups=audit.groups(g,[label]);n=len(groups)
        mat=np.asarray([x[ix].sum(axis=0) for ix in groups.values()])
        rng=np.random.default_rng(302612)
        draw=((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n] if label=='day' else rng.integers(n,size=(20000,n))
        count,hits,three,two=mat[draw].sum(axis=1).T
        ok=count>0
        out[label]=dict(precision=audit.quant(100*hits[ok]/count[ok]),tri=audit.quant(three),exact=audit.quant(two),
            omittingBest=(mat.sum(axis=0)-mat.max(axis=0))[2:].tolist(),
            improving=(mat[:,2:]>0).sum(axis=0).tolist(),groups=n)
    return out
def main():
    hist=[];rows=audit.prepare(hist)
    frozen=None
    sizes={}
    for day in sorted({e['day'] for e in rows}):
        start=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        prev=[e for e in hist if e['day']<day and e['settled'] and e['settled']<=start and e['features'] is not None]
        if frozen is None:frozen=model.fit(prev,True)
        train=[e for e in prev if e['tail15'] is not None]
        sizes[day]=len(train)
        assert len(train)>=200
        params=[fit_on(train,'market'),fit_on(train,'hybrid'),model.fit(train,True)]
        for e in rows:
            if e['day']!=day:continue
            e['stake']=e['protect_row'][2]
            e['cur']=e['source']=='third_place_marginal_fallback'
            e['fixed']=model.probability(frozen,e['features'])
            w=e['wc'];m=e['mc']
            s=e['signals']
            s['strict']=w is not None and w>=.65
            s['fixed55']=e['fixed'] is not None and e['fixed']>=.55
            s['fixed65']=e['fixed'] is not None and e['fixed']>=.65
            s['mid']=s['original'] and not s['strict']
            if w is not None and m is not None:
                e['marketFit'],e['combo'],e['equalWeather']=val(e,params)
                for k in ('equalWeather','marketFit','combo'):
                    s[k]=e[k]>=.55
                    s[k+'65']=e[k]>=.65
    emit('sizes',sizes)
    a=[e for e in rows if e['wc'] is not None]
    c=[e for e in a if e['mc'] is not None]
    emit('closedFit',evaluation(a,['wc','fixed']))
    emit('probability',evaluation(c,['equalWeather','marketFit','combo']))
    emit('comboEffect',bootstrap(c,np.array([[(e['combo']-e['rough'])**2-(e['equalWeather']-e['rough'])**2] for e in c])))
    for tag,mask in [('all',lambda e:True),('first',lambda e:e['day']<='2026-12-21'),('second',lambda e:e['day']>='2026-12-22'),('current',lambda e:e['cur'])]:
        g=[e for e in rows if mask(e)]
        z=[e for e in c if mask(e)]
        emit('rates_'+tag,{k:describe(g,k) for k in ['strict','mid','fixed55','fixed65']})
        emit('paired_'+tag,{k:describe(z,k) for k in ['equalWeather','marketFit','combo','equalWeather65','marketFit65','combo65']})
        emit('local_'+tag,{str(n):brief([e for e in g if e['wc'] is not None and e['wc']>=n/100]) for n in range(60,71)})
        emit('prizeBands_'+tag,{k:incidence([e for e in g if e['signals'][k]]) for k in ['strict','mid','original','fixed65']})
    emit('strict_effect',compare(rows,'strict'))
    emit('fixed_effect',compare(rows,'fixed65'))
    emit('strict_groups',sensitivity(rows,'strict'))
    for name,g in [('strict',a),('fixed65',a),('combo',c),('combo65',c)]:
        for m in audit.METHODS:
            emit('matched_'+name+'_'+m,placebo(g,m,name,['day','v']+(['stake'] if m=='protect' else [])))
    # Compare conditional transfer: new fitted probabilities vs equal-source weather controls.
    equal=[e for e in c if e['signals']['equalWeather']]
    new=[e for e in c if e['signals']['combo']]
    emit('switch',{'intersection':brief([e for e in new if e['signals']['equalWeather']]),
        'added':brief([e for e in new if not e['signals']['equalWeather']]),
        'removed':brief([e for e in equal if not e['signals']['combo']])})
    # Check which high payout exposures were lost by the previous rule.
    emit('topRisk',[[e['day'],e['k'],e['wc'],e['mc'],e['fixed'],e['pay'],e['protect_row'][4],e['pairs_row'][4],e['ticketRange']]
      for e in a if e['signals']['original'] and (e['protect_row'][4]>=3000 or e['pairs_row'][4]>=3000)])
    emit('strictTickets',[ [e['day'],e['k'],round(e['wc'],5),e['protect_row'][2],e['protect_row'][3],e['pairs_row'][3],e['rough']] for e in a if e['signals']['strict']])
    assert brief([e for e in rows if e['signals']['strict']])==[51,33,3,7400,3650,-3750,21,25500,20520,-4980]
    emit('complete',True)
if __name__=='__main__':main()
