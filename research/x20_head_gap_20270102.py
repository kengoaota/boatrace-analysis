"""Separate X20 head-choice check. Not an input to WATCH or review_signal.
Hypothesis fixed before the 2027-01-02 races. Earlier observations are diagnostic.
Compare head disagreement at constant per-race cost using only T-15 snapshots.
"""
from collections import Counter, defaultdict
from math import fsum
from x20_rank_features import PAIRS, TRIPLES, ordered
from x20_replay_cash import settle, summary
from x20_forward_audit_v1 import digest

START = '2027-01-02'
NAMES = ('K3', 'A3', 'relative', 'opposite', 'trifecta')
CURRENT = 'third_place_marginal_fallback'


def choose(k, a, two, three):
    # A3 and K3 have the same length and all slots except the first in common.
    assert len(a) == len(k) > 0 and a[1:] == k[1:]
    plans = {m: k for m in NAMES}
    plans['A3'] = a
    ha, hk = a[0][0], k[0][0]
    if ha == hk:
        return 'same_head', plans
    valid2 = bool(ordered(two, PAIRS))
    valid3 = bool(ordered(three, TRIPLES))
    if not (valid2 and valid3):
        return ('missing_both' if not valid2 and not valid3 else
                'missing_2' if not valid2 else 'missing_3'), plans

    def mass(book, head):
        return fsum(1.0 / book[p] for p in sorted(book) if p[0] == head)
    # The common normalization within each book cancels in both ratios.
    a3, k3 = mass(three, ha), mass(three, hk)
    left, right = mass(two, ha) * k3, mass(two, hk) * a3
    if a3 > k3:
        plans['trifecta'] = a
    if left > right:
        plans['relative'] = a
        return 'relative', plans
    if left < right:
        plans['opposite'] = a
        return 'opposite', plans
    return 'tie', plans


def report(g):
    result = dict(status=dict(Counter(label for _, label, _ in g)), arms={})
    ok = [(e, p) for e, _, p in g if e.get('w') and e.get('pay')]
    result['pending'] = len(g) - len(ok)
    base = [settle(e, p['K3']) for e, p in ok]
    for name in NAMES:
        cash = [settle(e, p[name]) for e, p in ok]
        assert all(u[2] == v[2] for u, v in zip(cash, base))
        s = summary(cash)
        wins = sorted((v[4] for v in cash), reverse=True)
        delta = [v[3] - u[3] for u, v in zip(base, cash)]
        changed = [(e, p) for e, p in ok if p[name] != p['K3']]
        high = [(e, p) for e, p in ok if e['pay'] >= 3000]
        def head(rows):
            return sum(any(t[0] == e['w'][0] for t in p[name]) for e, p in rows)
        result['arms'][name] = dict(
            score=s, changed=len(changed), head=head(ok),
            high=[len(high), head(high), sum(e['w'] in p[name] for e, p in high)],
            gain=sum(e['w'] in p[name] and e['w'] not in p['K3'] for e, p in changed),
            lost=sum(e['w'] not in p[name] and e['w'] in p['K3'] for e, p in changed),
            delta=sum(delta), noBestGain=sum(delta)-max([0]+delta),
            zero10=round(100*(s[4]-sum(wins[:10]))/s[3], 2) if s[3] else None)
    return result


def forward(future, rows, emit):
    source = {(r['day'], r['k']): r for r in rows if r['day'] >= '2026-12-29'}
    by = defaultdict(list)
    for e in future:
        d, t = e['day'], e['minute']
        if d < '2026-12-29':
            continue
        r = source[d, e['k']]
        o = r['windows'][str(t)]
        assert t in (8, 5) and o['decision'] == e['decision'] == r['cut'] - 60*t
        label, plans = choose(e['K3'], e['A3'], o.get('od2'), o.get('od3'))
        by[d].append((e, label, plans))

    past, test = [], []
    for d, g in sorted(by.items()):
        emit('headGapHash_'+d, digest(sorted([[e['k'], e['minute'], s, p] for e, s, p in g])))
        emit('headGap_'+d, dict(stage='prospective' if d >= START else 'exploration', **report(g)))
        (test if d >= START else past).extend(g)
    if past:
        emit('headGap_exploration_through_20270101', report(past))
    if test:
        emit('headGap_since_20270102', report(test))
        emit('headGap_current_since_20270102', report([v for v in test if v[0]['source'] == CURRENT]))
