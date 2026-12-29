"""Forward-only pairedThird, based on ad2ec88e, with the production K3 weights.
Inputs are the frozen decision features only. No results or closing prices.
"""
from itertools import permutations
from math import isfinite

START = '2026-12-30'
KEY = 'xRough3'
BOOK = frozenset(''.join(i) for i in permutations('123456',3))

def protected(core, reference, early, pairs, odds, prob):
    """K3 + the unchanged second-place candidate with the original 100x guard."""
    held = {p[:2] for p in core}
    extra = next((p for p in reference if p[:2] not in held), None)
    if extra is None or odds.get(extra,0)<30:
        return list(core)
    possible = [p for p,v in odds.items() if v>=30 and p[:2] not in held]
    def best(options):
        return min(options,key=lambda p:(-prob[p],p))
    if best(p for p in possible if p[0]==extra[0] and p[2]==extra[2])!=extra:
        return list(core)
    if early and not any(p[0]=='1' for p in pairs) and odds[extra]<100:
        extra = best(possible)
    return [*core,extra]

def select(core,reference,early,pairs,third,prices,prob):
    """Keep the base outside alerts. Never fill a ticket with incomplete prices."""
    if not core or not pairs or not third:
        return None
    ready = (isinstance(prices,dict) and prices.keys()==BOOK and
             all(type(v) in (float,int) and isfinite(v) and v>=1 for v in prices.values()))
    odds = prices if ready else {}
    base = protected(core,reference,early,pairs,odds,prob)
    low = min(odds.values()) if ready else None
    status = 'missing' if not ready else 'normal'
    picks = base
    paired = False
    if ready and low>=15:
        pool = [t for t,v in odds.items() if v>=30]
        if len(pool)<5:
            status = 'insufficient'
        else:
            status = 'alert'
            order = sorted(pool,key=lambda t:(t[1]+t[0] not in pairs,
                                              t[2] not in third,odds[t],t))[:3]
            picks = list(dict.fromkeys(base+order))[:3]
            if len(base)==1:
                first = picks[1]
                alternatives = [t for t in pool if t[:2]==first[:2] and t[2] in third
                                and t not in (base[0],first)]
                if alternatives:
                    picks[2] = min(alternatives,key=lambda t:(odds[t],t))
                    paired = True
    assert 1<=len(picks)==len(set(picks))<=3 and set(picks)<=BOOK
    assert status!='alert' or len(picks)==3
    return dict(p=picks,u=[],mode=status,min15=low,odds=[odds.get(p) for p in picks],
                baseN=len(base),paired=paired,rule='pairedThird-v1')

def freeze(day,row,minute,record,at):
    """Lock once alongside the first eligible live K3. No replacement at T-5."""
    if day<START or not record or minute not in (8,5) or row.get('done'):
        return
    methods=row['methods']
    core=methods.get('K3')
    if KEY in methods or not core or not core.get('live') or core['m']!=minute:
        return
    if not row['cut']-60*minute<=at<row['cut']-120:
        return
    methods[KEY]=dict(record,m=minute,at=int(at),live=True)
