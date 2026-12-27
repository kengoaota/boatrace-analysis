"""Frozen orientation counterfactual on older forecasts, paired risk and diversity tests."""
from podium_order_20261227 import *
def money(x):
    return summary(x)
def orientation(rows):
    weights=json.loads(Path('xstate/x-frozen-research-state.json').read_bytes())['order_60d_venue']
    test=Counter()
    for e in rows:
        if not e['pairs']:continue
        tm=datetime.fromtimestamp(e['decision']+420,JP)
        xp=Path('ind-snapshot' if e['day']==DAY else 'prior-ind')/e['day']/'x20_predictions'/e['k']/tm.strftime('%H%M')/'X20_60d_venue_frozen.json'
        if not xp.exists():
            test['missing']+=1;continue
        raw=json.loads(xp.read_bytes())
        q=dict(zip(triples,raw['probabilities']));p=pairmass(q)
        assert order(p)[:5]==e['pairs']
        v=int(e['v']);w=[a+b for a,b in zip(weights[0],weights[v])]
        bias=[w[i]-w[6+i] for i in range(6)]
        # Intervene ONLY in P(i before j | i,j are the leading two).
        # Preserve P({i,j} top two); compare both synthetic and native reversals.
        res={}
        for xy in pairs:
            yx=xy[::-1];i,j=map(int,xy);r=math.exp(bias[i-1]-bias[j-1])
            res[xy]=(p[xy]+p[yx])*r/(1+r)
            assert abs((p[xy]+p[yx])-(res[xy]+(p[xy]+p[yx])/(1+r)))<1e-9
        e['counter']=order(res)[:5]
        e['counterRev']=[x[::-1] for x in e['counter']]
        e['flip']=[x[::-1] for x in e['pairs']]
        if e['saved']:test['same_fallback']+=int(e['counter']==e['pairs'])
        test['checked']+=1
    emit('orientation_checks',dict(test))
def diversity(data):
    names=['pure','ath','exhibit','mot','place']
    z=[e for e in data if all(e.get(k) for k in names)]
    report={}
    if z:
        for a,b in combinations(names,2):
            report[a+'_'+b]=round(100*sum(len(set(e[a])&set(e[b])) for e in z)/len(z)/5,2)
        for e in z:
            votes=Counter(p for m in names for p in e[m])
            e['major']=sorted(votes,key=lambda p:(-votes[p],-sum(5-e[m].index(p) for m in names if p in e[m]),p))[:5]
    return [len(z),report,score(z,'pairs pure ath exhibit mot place major trained2')]
def main():
    rows,g,saved=deep_data()
    orientation(rows)
    active=[e for e in saved if e['narrow'] and e['eligible']]
    old=[e for e in rows if e['pairs'] and e['narrow'] and not e['saved'] and 'counter' in e]
    oldready=[e for e in old if e['eligible']]
    oldall=[e for e in rows if e['pairs'] and e['mode']!='third_place_marginal_fallback' and 'counter' in e]
    for label,z in [('native',oldall),('old',old),('oldready',oldready),('saved',saved),('active',active)]:
        emit('effect_'+label,score(z,'pairs counter counterRev flip'))
        emit('flip_'+label,[stability(z,'flip'),compare(z,'pairs','flip')])
    z=[e for e in rows if e['pairs']]
    if all('counter' in e for e in z):
        for e in z:
            for m in ['reverse2','dir2','group2','freegrp2','marketgrp2','trained2']:
                e['patch'+m]=e[m] if e['saved'] else e['pairs']
        emit('whole',score(z,'pairs patchreverse2 patchdir2 patchgroup2 patchfreegrp2 patchmarketgrp2 patchtrained2'))
    for label,z in [('saved',saved),('active',active)]:
        emit('day_'+label,{day:score([e for e in z if e['day']==day],'pairs flip group2 marketgrp2') for day in sorted(set(e['day'] for e in z))})
        emit('venue_'+label,{v:score([e for e in z if e['v']==v],'pairs flip group2 marketgrp2') for v in sorted(set(e['v'] for e in rows))})
        emit('reverse_'+label,{'ci':compare(z,'pairs','flip'),'group':compare(z,'pairs','marketgrp2'),'stability':stability(z,'flip')})
    emit('maxhit',sorted([[settle(e,e['flip'])[3],e['day'],e['k']] for e in active],reverse=True)[:5])
    emit('mixcheck',[stability(active,'mix3'),compare(active,'short2','mix3'),compare(active,'fair3','mix3')])
    emit('threeByDay',{day:score([e for e in active if e['day']==day],'short2 mix3 reverse3 fair3 trained3') for day in sorted(set(e['day'] for e in active))})
    for m in ['short2','mix3','fair3','trained3']:
        for e in g:e['apply'+m]=e[m] if e['saved'] and e['eligible'] else e['short2']
    emit('application',score(g,'applyshort2 applymix3 applyfair3 applytrained3'))
    # Prepared separately, using no G input in any of these five rankings.
    for e,p in zip(rows,prepare()):
        two,three=prices(e['od2'],e['od3'])
        e['pure']=order(two)[:5] if two else []
        for a,b in [('ath','athlete'),('exhibit','display'),('mot','motor'),('place','venue')]:
            e[a]=p['pred'].get(b,[])
    emit('diverse',diversity(active))
    emit('complete',True)
if __name__=='__main__':main()
