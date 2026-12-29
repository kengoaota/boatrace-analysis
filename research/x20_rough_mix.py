"""Supplementary disjoint trifecta portfolios, evaluated alongside the original methods."""
import hashlib,json
from collections import Counter,defaultdict
from x20_replay_cash import settle,summary
NAMES=['protect','tri','oneSwap','cap3','last3','stack','ref']
def mix(base,picks,prior):
    def unique(q):return list(dict.fromkeys(q))
    assert len(picks)==len(set(picks))==3 and base and len(set(base))==len(base)
    all_t=unique(base+picks)
    out=dict(protect=base,tri=picks,oneSwap=unique(base[:-1]+picks+base)[:len(base)],
        cap3=all_t[:3],last3=unique(base[-1:]+picks)[:3],stack=all_t,ref=prior)
    assert len(out['oneSwap'])==len(base) and len(out['cap3'])==len(out['last3'])==3
    return out
def metrics(rows):
    y=summary(rows);top=sorted([x[4] for x in rows],reverse=True)
    return y+[sum(p>=3000 for p in top),sum(p>=10000 for p in top),
        round(100*(y[4]-sum(top[:10]))/y[3],2) if y[3] else None]
def stats(items):
    return {k:metrics([settle(e,q[k]) for e,q in items]) for k in NAMES}
def report(days,emit):
    all_=[]
    for d,g in sorted(days.items()):
        z=[(e,mix(e['protect'],b['picks'],e['ref'])) for e,b in g if b['status']=='alert']
        all_.extend(z)
        pred=sorted([[e['k'],e['minute'],*[q[k] for k in NAMES]] for e,q in z])
        emit('roughMixHash_'+d,hashlib.sha256(json.dumps(pred,separators=(',',':')).encode()).hexdigest())
        emit('roughMix_'+d,stats(z))
    emit('roughMix_since_20261230',stats(all_))
    emit('roughMix_current_since_20261230',stats([(e,q) for e,q in all_ if e['source']=='third_place_marginal_fallback']))
