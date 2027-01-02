"""X20 high-payout study. Read-only, independent of WATCH and review_signal.
Use all wins and all stakes. Outcome bands are computed only after tickets lock.
Frozen on 2027-01-02 JST after races began. Tests start on the next full date.
"""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import json
from x20_rank_features import PAIRS, TRIPLES, ordered
from x20_replay_cash import settle, summary
from x20_forward_audit_v1 import digest

START = '2027-01-03'
HISTORY = '2026-12-09'
RECENT = '2026-12-29'
CURRENT = 'third_place_marginal_fallback'
ADD = ('edge', 'next', 'middle', 'long', 'market')
WATCH = ('ref', 'A', 'C', 'D', 'K', 'K3', 'A3')


def choices(core, prob, book, pairs=None):
    """Each arm adds at most one ticket to the same protected base."""
    pair = pairs is None
    universe = PAIRS if pair else TRIPLES
    prices = ordered(book, universe)
    if not prices:
        return 'missing_book', {}
    assert set(prob) == universe and set(core) <= universe
    avail = [t for t in prices if t not in core]
    held = set(core) if pair else set(pairs)
    heads = {t[0] for t in core}
    def supported(t):
        if pair:
            return t[::-1] in held
        return t[0] not in heads and (t[:2] in held or t[1]+t[0] in held)
    pool = [t for t in avail if book[t] >= 30 and supported(t)]
    if not pool:
        return 'no_support', {}
    qualified = [t for t in pool if prob[t] * book[t] >= 1]
    if not qualified:
        return 'below_threshold', {}
    mid = [t for t in avail if 30 <= book[t] < 100]
    long = [t for t in avail if book[t] >= 100]
    if not mid or not long:
        return 'unmatched', {}
    def best(group):
        return min(group, key=lambda t: (-prob[t], t))
    ticket = best(qualified)
    band = long if book[ticket] >= 100 else mid
    plan = dict(edge=ticket, next=best(avail), middle=best(mid),
                long=best(long), market=band[0])
    assert set(plan) == set(ADD) and all(t not in core for t in plan.values())
    return 'long' if band is long else 'middle', plan


def rate(x, n):
    return round(100*x/n, 2) if n else None


def band(y):
    return (y >= 1000) + (y >= 3000) + (y >= 10000)


def totals(cash):
    s = summary(cash)
    wins = sorted((x[4] for x in cash if x[4]), reverse=True)
    by = [[0, 0] for _ in range(4)]
    for y in wins:
        b = by[band(y)]
        b[0] += 1
        b[1] += y
    assert sum(v[0] for v in by) == s[1] and sum(v[1] for v in by) + s[9] == s[4]
    high = [x for x in cash if x[4] >= 3000]
    def omit(i):
        net = Counter()
        for row in cash:
            net[row[i]] += row[3]-row[2]
        return s[5] - max(net.values(), default=0)
    return dict(score=s, byPayout=by, highDays=len({x[0] for x in high}),
                highVenues=len({x[1] for x in high}),
                highPrizePct=rate(sum(x[4] for x in high),s[4]-s[9]),
                maxPrize=max(wins, default=0),
                zero=[rate(s[4]-sum(wins[:n]),s[3]) for n in (1,3,10)],
                omitBest=[omit(0),omit(1)])


def grade(g, pair, detail=True):
    base = 'mass80' if pair else 'A'
    benchmarks = ('mass80','fit10') if pair else WATCH
    pools = {m:[] for m in (*benchmarks,*ADD)}
    extra = {m:[] for m in ADD}
    exposure = Counter()
    flags = Counter()
    match = Counter()
    high = []
    for e in g:
        y = e['pay2'] if pair else e['pay']
        if not y or not e.get('w'):
            flags['pending'] += 1
            continue
        label, plans = e['study']
        exposure[band(y)] += 1
        flags[label] += 1
        for m in benchmarks:
            pools[m].append(settle(e,e[m]))
        prior = pools[base][-1]
        for name in ADD:
            if plans:
                x = plans[name]
                a = settle(e,[x])
                extra[name].append(a)
                cash = settle(e,e[base]+[x])
                assert cash[2] == prior[2]+100 and cash[3] == prior[3]+a[3]
                assert not (a[4] and prior[4])
                match[name] += x == plans['edge']
            else:
                cash = prior
            pools[name].append(cash)
        if y >= 3000 and detail:
            names = [m for m in benchmarks if pools[m][-1][4]]
            additions = [m for m in ADD if plans and extra[m][-1][4]]
            if names or additions:
                high.append([e['day'],e['k'],e['w'][:2] if pair else e['w'],y,names,additions])
    ans = dict(status=dict(flags), outcomes=[exposure[i] for i in range(4)],
               base={m:totals(pools[m]) for m in benchmarks},
               arms={}, sameAsEdge=dict(match))
    for m in ADD:
        full, inc = totals(pools[m]), totals(extra[m])
        assert all(full['score'][i]==ans['base'][base]['score'][i]+inc['score'][i]
                   for i in (1,3,4,5,9))
        assert full['score'][3] == sum(t[2] for t in pools['edge'])
        if pair:
            s = full['score']
            full['passBoth'] = bool(s[0] and 5*s[1] >= 4*s[0] and s[5] >= 0)
        ans['arms'][m] = dict(all=full, extra=inc)
    if detail:
        ans['highWins'] = high
    return ans


def exacta(rows, minimum, emit):
    from x20_pair_budget import prepare, fit, LOCK
    from x20_pair_probability import distribution, arrange
    src = {(r['day'],r['k']):r for r in rows}
    past = json.loads((Path(__file__).parent/'x20_refund_lanes_20261227.json').read_text())
    prepared = prepare(src)
    out = []
    for d, group in groupby(prepared, key=lambda p:p['day']):
        if d < minimum or d == '2026-12-28':
            continue
        g = list(group)
        w,_ = fit(prepared,src,d,g[0]['X'].shape)
        frozen, check = [], []
        for e in g:
            r = src[e['key']]
            o = r['windows'][str(e['minute'])]
            assert e['minute'] in (8,5) and o['decision']==r['cut']-60*e['minute']
            prob = distribution(e['X'],w)
            arms = arrange(prob,e['market'],e['x'])
            if d in LOCK:
                check.append([e['key'],e['minute'],arms])
            base = {m:arms[m] for m in ('fit10','mass80')}
            study = choices(base['mass80'],prob,o.get('od2'))
            frozen.append((e,base,study))
        if d in LOCK:
            assert digest(check)==LOCK[d], d
        if d >= RECENT:
            emit('tailPairBaseHash_'+d,digest([[e['key'],e['minute'],a] for e,a,_ in frozen]))
        for e,base,study in frozen:
            r = src[e['key']]
            refund = past.get(d+'/'+r['k'],'') if d <= '2026-12-27' else r.get('refund','')
            out.append(dict(day=d,v=r['v'],k=r['k'],source=e['source'],minute=e['minute'],
                            study=study,w=r['w'],pay2=r['pay2'],refund=refund,**base))
    return out


def report(tag, g, pair, emit):
    base = 'mass80' if pair else 'A'
    def subset(name, batch, detail=False):
        if batch:
            emit(tag+'_'+name, grade(batch,pair,detail))
    for d, group in groupby(g,key=lambda e:e['day']):
        if d < RECENT:
            continue
        z = list(group)
        emit(tag+'Hash_'+d,digest(sorted([[e['k'],e['minute'],e[base],e['study']] for e in z])))
        subset(d,z,True)
    history = [e for e in g if e['day'] < RECENT]
    subset('history',history)
    if history:
        byday = {}
        for d, group in groupby(history,key=lambda e:e['day']):
            a = grade(list(group),pair,False)
            byday[d] = {'exposure':a['status'], 'base':a['base'][base]['score'],
                        'add':{m:x['extra']['score'] for m,x in a['arms'].items()}}
        emit(tag+'_historyDays',byday)
    subset('exploration',[e for e in g if RECENT <= e['day'] <= '2027-01-01'])
    if pair:
        subset('from1231',[e for e in g if '2026-12-31' <= e['day'] <= '2027-01-01'])
    test = [e for e in g if e['day'] >= START]
    subset('since_20270103',test)
    subset('current_since_20270103',[e for e in test if e['source']==CURRENT])


def forward(ordered, rows, emit):
    # Only the initial research run needs to re-fit the old diagnostic sample.
    last = max(e['day'] for e in rows)
    minimum = HISTORY if last == '2027-01-01' else RECENT
    triples = [dict(e,study=e['tailPlan']) for e in ordered
               if e['day'] >= minimum and e['day'] != '2026-12-28']
    report('tail3',triples,False,emit)
    report('tail2',exacta(rows,minimum,emit),True,emit)
    emit('tail_complete',True)
