"""Independent checks of the frozen any31 rule. No changes to selections.
All cutoffs except 31 diagnose sensitivity only. No optimization or automatic switch.
"""
from collections import Counter, defaultdict
from itertools import combinations, groupby
from math import gcd, comb
import numpy as np
from x20_forward_audit_v1 import digest
from x20_high_payout_20270102 import START, CURRENT, RECENT, HISTORY, totals
from x20_long_check_20270102 import intervals
from x20_rank_features import TRIPLES, ordered
from x20_replay_cash import settle

LIMITS = (1, 21, 26, 31, 36, 41)


def lock(core, model, prices):
    # Cross-check the locked ticket against the exact saved window. Rebuild
    # rank including all 120 quotes, then choose controls without any outcomes.
    book = ordered(prices, TRIPLES)
    eligible = [(i,t) for i,t in enumerate(book,1) if prices[t] >= 100 and t not in core]
    if not model:
        assert not eligible
        return None
    pick, q, r = model
    assert (r,pick) in eligible and prices[pick] == q
    alt = [(i,t) for i,t in eligible if i >= 31 and t != pick]
    other = pick
    if r >= 31 and alt:
        _,other = min(alt,key=lambda pair:(abs(prices[pair[1]]-q),abs(pair[0]-r),pair[1]))
    # Ties broken lexically by ordered(). Also check whether a tied quote spans 30.
    first = 1+sum(prices[t]<q for t in book)
    last = sum(prices[t]<=q for t in book)
    assert first <= r <= last
    return (pick, r, q, other, prices[other], first, last)


def matched(groups):
    """Uniform sampling without replacement, same extra stake per day AND venue.
    Enumerate subsets within a stratum, convolve their finite distributions.
    Every draw keeps the same A bets. Tail areas here are descriptive only.
    """
    units = 100
    for cells in groups.values():
        for gross,_ in cells:
            units = gcd(units,gross)
    observed = expected = count = exchangeable = varied = 0
    dist = np.ones(1)
    for key in sorted(groups):
        cells = groups[key]
        n = len(cells)
        k = sum(flag for _,flag in cells)
        count += k
        if not k:
            continue
        observed += sum(g for g,b in cells if b)
        expected += sum(g for g,_ in cells)*k/n
        if k<n:
            exchangeable += 1
        hist = Counter(sum(z) for z in combinations([g//units for g,_ in cells],k))
        ways = comb(n,k)
        assert sum(hist.values()) == ways
        if len(hist)>1:
            varied += 1
        if len(hist)==1 and 0 in hist:
            continue
        add = np.zeros(len(dist)+max(hist))
        for offset,freq in hist.items():
            add[offset:offset+len(dist)] += dist*(freq/ways)
        dist = add
    assert abs(dist.sum()-1)<1e-8
    assert abs((dist*np.arange(len(dist))).sum()*units-expected)<1e-5
    cdf = np.cumsum(dist)
    cost = 100*count
    stats = (np.searchsorted(cdf,[.025,.5,.975])*units-cost).tolist()
    return dict(strata=len(groups),canSwap=exchangeable,variableCash=varied,
                n=count,observedNet=observed-cost,randomMeanNet=round(expected-cost,2),
                net025_50_975=stats,gePct=round(100*float(dist[observed//units:].sum()),4))


def audit(rows, detail=False):
    strata = defaultdict(list)
    common = {m:[] for m in ('model','closest','A','ref','all100')}
    added = {m:[] for m in ('model','closest')}
    ranks = {l:[] for l in LIMITS}
    flags = Counter()
    distances = []
    wins = []
    for e,p in rows:
        base = settle(e,e['A'])
        common['A'].append(base)
        common['ref'].append(settle(e,e['ref']))
        broad = a = b = base
        if p:
            t,rank,q,u,quote_u,first,last = p
            include = rank>=31
            cash = settle(e,[t])
            strata[e['day'],e['v']].append((cash[3],include))
            broad = settle(e,e['A']+[t])
            for l in LIMITS:
                if rank>=l:
                    ranks[l].append(cash)
            if first<=30<last:
                flags['boundaryTies'] += 1
            if include:
                ctrl = settle(e,[u])
                a,b = broad,settle(e,e['A']+[u])
                assert a[2]==b[2]==base[2]+100
                assert a[3]==base[3]+cash[3] and b[3]==base[3]+ctrl[3]
                if u==t:
                    flags['sameNoAlternative'] += 1
                distances.append(abs(quote_u-q)/q*100)
                added['model'].append(cash)
                added['closest'].append(ctrl)
                if detail and (cash[4] or ctrl[4]):
                    wins.append([e['k'],rank,t,q,cash[4],u,quote_u,ctrl[4]])
        for m,line in (('model',a),('closest',b),('all100',broad)):
            common[m].append(line)
    extra = {m:totals(x) for m,x in added.items()}
    full = {m:totals(x) for m,x in common.items()}
    assert extra['model']['score']==totals(ranks[31])['score']
    assert full['model']['score'][3]==full['closest']['score'][3]
    answer = dict(flags=dict(flags),full=full,extra=extra,
                  rankStart={str(l):totals(z)['score'] for l,z in ranks.items()},
                  quoteDiffPct=np.percentile(distances,[50,90,100]).round(3).tolist() if distances else [])
    if detail:
        answer['wins'] = wins
    else:
        answer['paired95'] = intervals([e for e,p in rows],common)
        answer['random'] = matched(strata)
        assert answer['random']['observedNet']==extra['model']['score'][5]
        answer['byDay'] = {d:totals([r for r in added['model'] if r[0]==d])['score']
                           for d in sorted({e['day'] for e,p in rows})}
    return answer


def forward(z, rows, emit):
    source = {(r['day'],r['k']):r for r in rows}
    plans = []
    for e in z:
        d = e['day']
        if d<HISTORY or d=='2026-12-28':
            continue
        row = source[d,e['k']]
        window = row['windows'][str(e['minute'])]
        assert e['minute'] in (8,5) and window['decision']==row['cut']-60*e['minute']
        model = e['longAudit'][1].get('model')
        plans.append((e,lock(e['A'],model,window.get('od3'))))
    usable = [(e,p) for e,p in plans if e.get('w') and e.get('pay')]
    for d,it in groupby(plans,key=lambda x:x[0]['day']):
        if d<RECENT:
            continue
        part = list(it)
        emit('rankCheckHash_'+d,digest(sorted([[e['k'],e['minute'],e['A'],p] for e,p in part])))
        batch = [(e,p) for e,p in part if e.get('w') and e.get('pay')]
        if batch:
            emit('rankCheck_'+d,audit(batch,True))
    for label,test in [('history',lambda e:e['day']<RECENT),
                       ('exploration',lambda e:RECENT<=e['day']<='2027-01-01'),
                       ('current_exploration',lambda e:RECENT<=e['day']<='2027-01-01' and e['source']==CURRENT),
                       ('since_20270103',lambda e:e['day']>=START),
                       ('current_since_20270103',lambda e:e['day']>=START and e['source']==CURRENT)]:
        batch = [(e,p) for e,p in usable if test(e)]
        if batch:
            emit('rankCheck_'+label,audit(batch))
    emit('rankCheck_complete',True)
