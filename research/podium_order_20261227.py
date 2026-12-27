"""Hold outcome group mass fixed while replacing pair direction or full placement.
Research only. Both code and settled-sample inputs are pinned; settlement is separate.
"""
from podium_20261227 import *
from collections import defaultdict,Counter
from itertools import combinations
import hashlib
def groupmass(q,grouping):
    a=defaultdict(float)
    for x,w in q.items():a[grouping(x)]+=w
    return a
def trio(x):return ''.join(sorted(x))
def two_unordered(x):return ''.join(sorted(x[:2]))
def pairmass(q):return groupmass(q,lambda x:x[:2])
def redistribute(base,alt,grouping):
    orig=groupmass(base,grouping);den=groupmass(alt,grouping)
    out={x:orig[grouping(x)]*alt[x]/den[grouping(x)] for x in alt}
    check=groupmass(out,grouping)
    assert max(abs(check[k]-v) for k,v in orig.items())<1e-9 and abs(sum(out.values())-1)<1e-6
    return out
def quotes(e,q,fit,free):
    # Preserve the original two-boat set probability, or three-boat set probability.
    pair=pairmass(q);m=fit[1]
    alt={}
    for x in triples:
        p=x[:2];r=p[::-1]
        alt[x]=(pair[p]+pair[r])*m[p]/(m[p]+m[r])*q[x]/pair[p]
    assert max(abs(v-groupmass(alt,two_unordered)[k]) for k,v in groupmass(q,two_unordered).items())<1e-8
    m3=normal({k:1/v for k,v in e['od3'].items()}) if e['od3'] else fit[2]
    return {'orig':q,'dir':alt,'group':redistribute(q,fit[2],trio),'freegrp':redistribute(q,free[2],trio),
      'marketgrp':redistribute(q,m3,trio),'inverse':redistribute(fit[2],q,trio),'trained':fit[2],'noPrice':free[2]}
def deep_data():
    rows,g=dataset()
    direct(rows,g)
    clean=[{k:r[k] for k in ('day','v','k','decision','settled','entry','ex','od2','od3','w')} for r in rows]
    fitted,_=walk(clean)
    path=Path('xstate/x-frozen-research-state.json')
    weight=json.loads(path.read_bytes())['order_60d_venue']
    statehash=hashlib.sha256(path.read_bytes()).hexdigest()
    s=Counter();err=[];flips=Counter();check=Counter();sample=[]
    for e in rows:
        tm=datetime.fromtimestamp(e['decision']+420,JP)
        e['new']=e['day']==DAY and tm.isoformat()>'2026-12-27T19:29:00+09:00'
        if not (e['saved'] and e['pairs']):continue
        s['saved']+=1
        root=Path('ind-snapshot' if e['day']==DAY else 'prior-ind')/e['day']
        xp=root/'x20_predictions'/e['k']/tm.strftime('%H%M')/'X20_60d_venue_frozen.json'
        gp=root/'predictions'/e['k']/tm.strftime('%H%M')/'G_independent_positions.json'
        x=json.loads(xp.read_bytes());gg=json.loads(gp.read_bytes())
        assert x['g_source_mode']=='third_place_marginal_fallback'
        q=dict(zip(triples,x['probabilities']))
        assert order(pairmass(q))[:5]==e['pairs']
        s['sameOrder']+=1
        s['gFileVerified']+=hashlib.sha256(gp.read_bytes()).hexdigest()==x.get('g_file_sha256')
        s['stateVerified']+=statehash==x.get('state_sha256')
        s['skip']+=gg.get('decision')=='skip'
        s['entryOnly']+=gg.get('history_status')=='entry_only_fallback'
        s['noExhibit']+=not x.get('exhibition_fetched_at')
        # Calibrated X20 log-odds between abc and bac with the same third k.
        # Third-only priors cancel within this pair. Test all 60 reversals per race.
        v=int(e['v']);w=[a+b for a,b in zip(weight[0],weight[v])]
        bias=[w[i]-w[6+i] for i in range(6)]
        for i,j in combinations(lanes,2):
            ratio=bias[int(i)-1]-bias[int(j)-1]
            for k in lanes:
                if k in (i,j):continue
                err.append(abs(math.log(q[i+j+k]/q[j+i+k])-ratio))
            flips[(e['v'],i+j,round(ratio,10))]+=1
        fit=fitted[e['day'],e['k']]['fit'];free=fitted[e['day'],e['k']]['free']
        alt=quotes(e,q,fit,free)
        wnr=e['w'];unordered=two_unordered(wnr)
        e['truthpair']=unordered
        e['actual1']=int(wnr[0]=='1')
        for k,z in alt.items():
            rank=order(pairmass(z))
            e[k+'2']=rank[:5]
            e[k+'abc']=order(z)[:5]
            e[k+'B']=order(groupmass(z,two_unordered))[:5]
            e[k+'U']=order(groupmass(z,trio))[:5]
            e[k+'correct']=int(pairmass(z)[wnr[:2]]>pairmass(z)[wnr[1]+wnr[0]])
            if not e['narrow']:continue
            n=len(e['short2'])
            t=e['t'][0]
            e[k+'3']=e[k+'abc'][:n]
            e[k+'keep']=[p+t for p in rank if t not in p][:n]
            e[k+'tail']=[p+t for p in rank[2:] if t not in p][:n]
            e[k+'3all']=e[k+'abc'][:1 if e['low'] else 3 if not e['eligible'] else 2 if e['signal']['F']+int(not e['signal']['E'])+e['signal']['T']>=2 else 1]
        assert e['orig2']==e['pairs']
        e['reverse2']=[p[::-1] for p in e['pairs']]
        e['mix2']=list(dict.fromkeys(e['trained2'][:3]+e['pairs']+e['trained2']))[:5]
        if e['narrow']:
            n=len(e['short2'])
            e['reverse3']=[p[1]+p[0]+p[2] for p in e['short2']]
            e['market3']=sorted(e['od3'],key=e['od3'].get)[:n] if e['od3'] else []
            e['mix3']=list(dict.fromkeys(e['trained3'][:1]+e['short2']))[:n]
        sample.append(e)
    assert len(sample)>0
    emit('reversal',[dict(s),len(err),max(err),len(flips),len(set((v,k) for v,k,b in flips))])
    return rows,g,sample
def evaluation(rows,g,sample):
    names=['orig','dir','group','freegrp','marketgrp','inverse','trained','noPrice']
    panel2=' '.join([k+'2' for k in names]+['reverse2','mix2'])
    panel3='short2 fair3 market3 reverse3 mix3 '+' '.join([k+'3' for k in names])
    pos=' '.join([k+m for k in ['orig','dir','group','trained'] for m in ['keep','tail','3all']])
    on=[e for e in sample if e['narrow']]
    sub={'all':sample,'full':on,'active':[e for e in on if e['eligible']],'prior':[e for e in on if e['eligible'] and not e['new']],
         'additional':[e for e in on if e['new']],'short':[e for e in on if not e['eligible']],
         'odds':[e for e in on if e['od3'] and e['eligible']]}
    for k,z in sub.items():
        emit('exact_'+k,score(z,panel2))
        if k!='all':
            emit('triple_'+k,score(z,panel3))
            emit('cross_'+k,score(z,pos))
        def quality(m):
            return [len(z),sum(e['actual1'] for e in z),sum(any(x[0]=='1' for x in e[m+'2']) for e in z),
               sum(e['actual1'] and e['w'][:2] in e[m+'2'] for e in z),sum(e['truthpair'] in e[m+'B'] for e in z),
               sum(e[m+'correct'] for e in z),sum(trio(e['w']) in e[m+'U'] for e in z)]
        emit('quality_'+k,{m:quality(m) for m in names})
    active=sub['active'];a2='orig2 dir2 group2 trained2';a3='short2 fair3 orig3 dir3 group3 trained3'
    emit('daily',{d:score([e for e in active if e['day']==d],a2+' '+a3) for d in sorted(set(e['day'] for e in active))})
    emit('ci2',{k:compare(active,'orig2',k) for k in ['dir2','group2','trained2']})
    emit('ci3',{k:compare(active,'short2',k) for k in ['dir3','group3','trained3','fair3']})
    emit('sameOdds',{k:score([e for e in active if e['band']==k],a3) for k in sorted(set(e['band'] for e in active))})
    emit('venues',{v:score([e for e in active if e['v']==v],a2+' '+a3) for v in sorted(set(e['v'] for e in rows))})
    for e in g:
        for k in ['group3','dir3','trained3','fair3']:
            e['fix'+k]=e[k] if e['saved'] else e['short2']
            e['active'+k]=e[k] if e['saved'] and e['eligible'] else e['short2']
    emit('expand',score(g,'short2 fixgroup3 fixdir3 fixtrained3 fixfair3 activegroup3 activedir3 activetrained3 activefair3'))
    emit('complete',True)
if __name__=='__main__':evaluation(*deep_data())
