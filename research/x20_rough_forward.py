"""Independent 15x floor, X20 reverse pair and third-priority trifecta replay.
Only predecision features enter predict(). Never merge these picks into WATCH."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from x20_rough_choice import market,candidates
from x20_replay_cash import summary,settle

START='2026-12-30'
CURRENT='third_place_marginal_fallback'

def predict(odds,pairs,third):
    p=market(odds)
    if p is None:return dict(status='missing_odds')
    facts=dict(min15=p[3])
    if p[3]<15:return dict(**facts,status='below_floor')
    if not pairs or not third:return dict(**facts,status='missing_rankings')
    lines=candidates(odds,pairs,third,None)
    if not lines:return dict(**facts,status='insufficient_pool')
    picks=lines['mirror'][:3]
    return dict(**facts,status='alert',picks=picks,odds=[odds[t] for t in picks],
        reverse=[t[1]+t[0] in pairs for t in picks],third=[t[2] in third for t in picks],
        control=lines['low'][:3],direct=lines['joint'][:3])

def digest(items):
    return sha256(json.dumps(sorted([[e['day'],e['k'],e['minute'],b] for e,b in items]),
        sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def evaluate(g):
    alerts=[(e,b) for e,b in g if b['status']=='alert']
    usable=[e for e,b in g if b['status'] in ('alert','below_floor')]
    r=dict(status=dict(Counter(b['status'] for e,b in g)),all=len(g),
        eligible=len(usable),roughEligible=sum(e['pay']>=3000 for e in usable),
        roughAll=sum(e['pay']>=3000 for e,b in g),alerts=len(alerts),
        rough=sum(e['pay']>=3000 for e,b in alerts))
    for name in ['picks','direct','control','protect','K3','ref']:
        cash=[settle(e,b[name] if name in b else e[name]) for e,b in alerts]
        a=summary(cash);top=sorted([v[4] for v in cash],reverse=True)
        r[name]=dict(amounts=a,high=sum(t>=3000 for t in top),over10k=sum(t>=10000 for t in top),
            roiZero10=round(100*(a[4]-sum(top[:10]))/a[3],2) if a[3] else None)
    return r

def report(total,sources,emit):
    days=defaultdict(list)
    for e in total:
        if e['day']<START:continue
        r=sources[e['day'],e['k']]
        o=r['windows'][str(e['minute'])]
        assert e['minute'] in (8,5) and o['decision']==r['cut']-60*e['minute']
        b=predict(o.get('od3'),o['pairs'],o['t'])
        days[e['day']].append((e,b))
    pool=[]
    for d,g in sorted(days.items()):
        pool.extend(g)
        emit('rough15Hash_'+d,digest(g))
        emit('rough15_'+d,evaluate(g))
        emit('rough15Replay_'+d,sorted([[e['k'],e['minute'],b['min15'],b['picks'],b['odds']]
             for e,b in g if b['status']=='alert']))
    emit('rough15_since_20261230',evaluate(pool))
    emit('rough15_current_since_20261230',evaluate([(e,b) for e,b in pool if e['source']==CURRENT]))
    from x20_rough_mix import report as paired_report
    paired_report(days,emit)
    from x20_rough_slot_watch import report as slot_report
    slot_report(days,sources,emit)
