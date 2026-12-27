"""Read-only X20 challenger. No network, result input, persistence or execution.
Caller supplies timestamp-validated 15-minute books for a single race.
Only the 6-lane third-place fallback mode is eligible for a direction change.
"""
from itertools import permutations
from math import isfinite

LANES='123456'
def keys(n):
    return {''.join(z) for z in permutations(LANES,n)}
P2=keys(2)
P3=keys(3)

def clean(book,expected):
    if not book or set(book)!=expected:return {}
    try:
        if any(isinstance(v,bool) for v in book.values()):return {}
        out={k:float(v) for k,v in book.items()}
        return out if all(isfinite(v) and v>=1 for v in out.values()) else {}
    except (ValueError,TypeError,OverflowError):
        return {}

def direction(picks,source,od2,od3):
    """Keep stake and every unordered set. Invalid data cannot silently trigger a flip."""
    original=list(picks)
    if len(original)!=5 or len(set(original))!=5 or not all(p in P2 for p in original):
        raise ValueError('five distinct exacta tickets required')
    out={key:original.copy() for key in ['flip','race','each','lane','threshold','evens']}
    if source!='third_place_marginal_fallback':return out,{'book':'ineligible'}
    a=clean(od2,P2);b=clean(od3,P3)
    rev=[p[::-1] for p in original]
    out['flip']=rev
    m={p:1/v for p,v in a.items()} if a else {p:sum(1/b[p+t] for t in LANES if t not in p) for p in sorted(P2)} if b else {}
    if not m:return out,{'book':'none'}
    q={p:v/sum(m.values()) for p,v in m.items()}
    lane1=sum(q['1'+i] for i in LANES[1:])
    price=min([a['1'+i] for i in LANES[1:]]) if a else None
    if sum(q[p] for p in rev)>sum(q[p] for p in original)+1e-12:out['race']=rev
    def choose(p):
        r=p[::-1]
        if r in original:return p
        return r if q[r]>q[p]+1e-12 else p
    out['each']=[choose(p) for p in original]
    out['lane']=[choose(p) if '1' in p else p for p in original]
    if price is not None and price<3.5:out['threshold']=rev
    if lane1>=.5:out['evens']=rev
    for tickets in out.values():
        assert len(set(tickets))==5
        assert all(sorted(o)==sorted(p) for o,p in zip(original,tickets))
    return out,{'book':'2' if a else '3','one':lane1,'shortest':price}

def self_check():
    original=['12','21','31','41','52']
    before=original.copy();a={k:10 for k in P2};b={k:20 for k in P3}
    a['13']=2;a['15']=3.5
    x,t=direction(original,'third_place_marginal_fallback',a,b)
    assert x['each']==['12','21','13','41','52'] and t['book']=='2'
    a['13']=3.5
    y,t=direction(original,'third_place_marginal_fallback',a,b)
    assert t['shortest']==3.5 and y['threshold']==original
    a['12']=float('nan')
    assert direction(original,'third_place_marginal_fallback',a,b)[1]['book']=='3'
    b.pop('123')
    y,t=direction(original,'third_place_marginal_fallback',a,b)
    assert t['book']=='none' and y['race']==original
    assert all(s==original for s in direction(original,'native_order_distribution',a,b)[0].values())
    assert original==before
    try:direction(['12']*5,'third_place_marginal_fallback',a,b)
    except ValueError:return True
    raise AssertionError('duplicate picks accepted')
