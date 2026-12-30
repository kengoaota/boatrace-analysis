"""Research only. Keep the last trifecta. An overlapping second pick can cover its ordered pair."""
from x20_replay_cash import settle,basket

def overlap(ordered,trios):
    assert len(ordered)+len(trios)==3 and len(ordered)>=2
    p=ordered[-2]
    rest=ordered[:-2]+ordered[-1:]
    samePair=any(t[:2]==p[:2] for t in rest)
    sameSet=any(sorted(t)==sorted(p) for t in rest+trios)
    return samePair,sameSet

def exchange(ordered,trios):
    if not any(overlap(ordered,trios)):return (ordered,trios,[])
    return (ordered[:-2]+ordered[-1:],trios,[ordered[-2][:2]])

def score(e,t):
    a,b,c=t
    if b and e.get('trio') is None:return None
    one=basket(e,a,b)
    if not c:return one
    two=settle(e,c)
    return one[:2]+tuple(one[i]+two[i] for i in range(2,6))
