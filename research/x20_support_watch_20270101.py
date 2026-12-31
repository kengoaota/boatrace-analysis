"""Isolated X20 diagnostics. Through 2026-12-31 exploration only.
Use fitted exacta and marginal third lists from the same decision window.
These choices never feed WATCH, training, publication or review_signal.
"""
from collections import defaultdict
from x20_replay_cash import settle,summary
from x20_forward_audit_v1 import digest
from x20_rank_features import ordered,TRIPLES

START='2027-01-01'
NAMES=('base','direct','reverse','either')

def lock(k3,pairs,third,book):
    # Keep all tickets under 30x and all supported tickets. At most one change.
    plans={m:list(k3) for m in NAMES}
    rank=ordered(book,TRIPLES)
    if not rank or len(pairs)!=5 or len(third)!=2:return plans
    def direct(t):return t[:2] in pairs and t[2] in third
    def reverse(t):return t[1]+t[0] in pairs and t[2] in third
    def either(t):return direct(t) or reverse(t)
    weak=[t for t in k3 if book[t]>=30 and not either(t)]
    if not weak:return plans
    old=max(weak,key=lambda t:(book[t],t))
    pool=[t for t in rank if t not in k3 and book[t]>=30 and (book[t]>=100)==(book[old]>=100)]
    for name,keep in [('direct',direct),('reverse',reverse),('either',either)]:
        new=next((t for t in pool if keep(t)),old)
        plans[name]=[new if t==old else t for t in k3]
        assert len(set(plans[name]))==len(k3) and len(set(k3)-set(plans[name]))<=1
    return plans

def report(g):
    def counts(rows):
        ok=[(e,p) for e,p in rows if e.get('prod2') and e.get('marginal3')]
        pairs=[(e,p) for e,p in ok if e['w'][:2] in e['prod2']]
        joint=[(e,p) for e,p in pairs if e['w'][2] in e['marginal3']]
        rev=[(e,p) for e,p in ok if e['w'][:2] not in e['prod2'] and e['w'][1]+e['w'][0] in e['prod2']]
        return [len(rows),len(ok),len(pairs),len(joint),sum(e['w'] not in p['base'] for e,p in joint),
                len(rev),sum(e['w'][2] in e['marginal3'] for e,p in rev)]
    def stats(name):
        cash=[settle(e,p[name]) for e,p in g]
        s=summary(cash)
        wins=sorted([a[4] for a in cash],reverse=True)
        delta=[a[3]-settle(e,p['base'])[3] for (e,p),a in zip(g,cash)]
        return dict(score=s,zero10=round(100*(s[4]-sum(wins[:10]))/s[3],2) if s[3] else None,
            changed=sum(p[name]!=p['base'] for e,p in g),delta=sum(delta),
            gained=sum(e['w'] in p[name] and e['w'] not in p['base'] for e,p in g),
            lost=sum(e['w'] not in p[name] and e['w'] in p['base'] for e,p in g),
            noBestGain=sum(delta)-max([0]+delta),mid=sum(3000<=w<10000 for w in wins),
            large=sum(w>=10000 for w in wins))
    return dict(tiers=[counts([(e,p) for e,p in g if lo<=e['pay']<hi]) for lo,hi in
        [(0,3000),(3000,10000),(10000,float('inf'))]],
        pair=summary([settle(e,e['prod2']) for e,p in g if e.get('prod2') and e.get('pay2')]),
        plans={m:stats(m) for m in NAMES})

def forward(future,rows,emit):
    src={(r['day'],r['k']):r for r in rows if r['day']>='2026-12-29'}
    by=defaultdict(list)
    for e in future:
        d=e['day']
        if d<'2026-12-29':continue
        r=src[d,e['k']];m=e['minute'];o=r['windows'][str(m)]
        assert m in (8,5) and e['decision']==o['decision']==r['cut']-60*m
        x=e.get('prod2') or [];t=e.get('marginal3') or []
        p=lock(e['K3'],x,t,o.get('od3'))
        by[d].append((e,p))
    unseen=[]
    for d,g in sorted(by.items()):
        emit('supportHash_'+d,digest(sorted([[e['k'],e['minute'],e.get('prod2'),e.get('marginal3'),p] for e,p in g])))
        eligible=[(e,p) for e,p in g if e.get('w') and e.get('pay')]
        emit('support_'+d,dict(stage='prospective' if d>=START else 'exploration',
             pending=len(g)-len(eligible),**report(eligible)))
        if d>=START:unseen.extend(eligible)
    if unseen:
        emit('support_since_20270101',report(unseen))
        emit('support_current_since_20270101',report([(e,p) for e,p in unseen if e['source']=='third_place_marginal_fallback']))
