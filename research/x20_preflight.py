"""Shadow only. Score pre-race inputs from timestamped data, never publish or place bets.
The caller must supply verified 15-minute quotes and as-of historical counts.
This module takes no race result, payout, or race label as a prediction input.
"""
from datetime import datetime,timezone
from itertools import permutations
from math import isfinite
from x20_shadow_direction import direction,clean,P3
ORDERS=[''.join(x) for x in permutations('123456',3)]

def from_x20(doc, race, cutoff, committed_at, asof):
    if not all(isfinite(t) for t in (cutoff,committed_at,asof)) or not (0<committed_at<=asof<cutoff):
        raise ValueError('invalid observation window')
    if doc.get('key')!=race or doc.get('status')!='saved' or doc.get('retrospective') is not False:
        raise ValueError('unusable source')
    if doc.get('model')!='X20_60d_venue_frozen':raise ValueError('unexpected model')
    def parse(k):
        val=datetime.fromisoformat(doc[k])
        if val.utcoffset() is None:raise ValueError('timestamp lacks zone')
        return val.timestamp()
    if parse('cutoff')!=cutoff:raise ValueError('cutoff mismatch')
    t=parse('calculated_at')
    if not (t<=asof and t<=committed_at+1):raise ValueError('late calculation')
    for k in ['entry_fetched_at','g_calculated_at','exhibition_fetched_at']:
        if doc.get(k) and parse(k)>min(t,asof):raise ValueError('future input')
    q=doc['probabilities']
    if len(q)!=120 or any(not isfinite(p) or p<0 for p in q) or abs(sum(q)-1)>1e-6:
        raise ValueError('invalid probability vector')
    mass={}
    for xyz,p in zip(ORDERS,q):
        mass[xyz[:2]]=mass.get(xyz[:2],0)+p
    return sorted(mass,key=lambda k:(-mass[k],k))[:5]

def score_shadow(original,source,third,stats,book2,book3,leader):
    variants,meta=direction(original,source,book2,book3)
    if third not in '123456' or len(third)!=1 or leader not in P3:
        raise ValueError('invalid candidate')
    if set(stats)!=set('FET') or any(not (type(n)==type(h)==int and 0<=h<=n) for n,h in stats.values()):
        raise ValueError('invalid historical counts')
    ready=min(n for n,h in stats.values())>=3
    quote=clean(book3,P3)
    def passes(k,p):
        n,h=stats[k]
        return h*10>=p*n
    votes=sum([passes('F',6),not passes('E',6),passes('T',5)]) if ready else None
    cap=1 if quote and min(quote.values())<=8 else 3 if not ready else 2 if votes>=2 else 1
    original3=[p+third for p in original[2:] if third not in p][:cap]
    alt=list(dict.fromkeys([leader]+original3))[:len(original3)] if ready and source=='third_place_marginal_fallback' else original3.copy()
    return {'shadow_only':True,'two':variants,'three_original':original3,'three_mix':alt,'cap':cap,'votes':votes,'source':meta['book']}

def checks():
    n=1700000000
    tz=lambda x:datetime.fromtimestamp(x,timezone.utc).isoformat()
    good={'status':'saved','key':'01-01','retrospective':False,'cutoff':tz(n),'calculated_at':tz(n-600),'model':'X20_60d_venue_frozen','probabilities':[1/120]*120}
    def run(d,c=n-560):
        return from_x20(d,'01-01',n,c,n-420)
    assert run(good)==['12','13','14','15','16']
    bad=[dict(good,retrospective=True),dict(good,key='01-02'),dict(good,calculated_at=tz(n-120)),dict(good,entry_fetched_at=tz(n-30)),dict(good,probabilities=[float('nan')]*120),dict(good,probabilities=[1.]),dict(good,cutoff=tz(n+10))]
    for d,c in [(d,n-560) for d in bad]+[(good,n-419)]:
        try:run(d,c)
        except ValueError:continue
        raise AssertionError('invalid source accepted')
    original=['12','21','13','14','15']
    f=lambda stats,q:score_shadow(original,'third_place_marginal_fallback','6',stats,{},q,'136')
    s={'F':(5,3),'E':(5,3),'T':(4,2)}
    assert f(s,{})['three_mix']==['136','146']
    assert f(s,{k:8 for k in P3})['three_mix']==['136']
    assert f(dict(s,F=(5,2)),{})['cap']==1
    assert f(dict(s,E=(5,2),F=(5,2)),{})['cap']==2
    assert f(dict(s,E=(2,1)),{})['three_mix']==['136','146','156']
    return True
