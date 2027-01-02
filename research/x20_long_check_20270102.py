"""Secondary falsification of the 100x slot, not a change to any prior ticket.
First eligible date 2027-01-03. No new selection thresholds from observed payouts.
"""
from collections import Counter, defaultdict
from itertools import groupby
import numpy as np
from x20_high_payout_20270102 import START, HISTORY, RECENT, CURRENT, totals
from x20_rank_features import TRIPLES, ordered
from x20_replay_cash import settle
from x20_forward_audit_v1 import digest

ARMS = ('model', 'cheapest', 'allBooks', 'complement')


def capture(core, plan, prob, book):
    # Inputs are forecast-only. Never use realized payout or final rank here.
    prices = ordered(book, TRIPLES)
    if not prices:
        assert not plan
        return 'absent', {}
    pool = [t for t in prices if book[t] >= 100 and t not in core]
    if not pool:
        assert not plan
        return 'no_target', {}
    best = min(pool, key=lambda t:(-prob[t],t))
    if plan:
        assert plan['long'] == best
    def freeze(t):
        return (t, book[t], prices.index(t)+1)
    return ('active' if plan else 'inactive'), dict(model=freeze(best), cheapest=freeze(pool[0]))


def intervals(batch, ids):
    # Each row uses the full race population including non-triggered races.
    if len({e['day'] for e in batch}) < 4:
        return {}
    rng = np.random.default_rng(1032027)
    ans = {}
    for label in ('day','v'):
        keys = sorted({e[label] for e in batch})
        n = len(keys)
        idx = rng.integers(n,size=(12000,n)) if label=='v' else (
            (rng.integers(n,size=(12000,(n+2)//3,1))+np.arange(3))%n).reshape(12000,-1)[:,:n]
        group = {k:[i for i,e in enumerate(batch) if e[label]==k] for k in keys}
        amt = {}
        for name,cash in ids.items():
            matrix = np.array([[sum(cash[i][j] for i in ix) for j in [2,3]] for ix in group.values()])
            amt[name] = matrix[idx].sum(1).T
        cost,gross = amt['model']
        ci = lambda arr:np.percentile(arr,[2.5,97.5]).round(2).tolist()
        ans[label] = dict(n=n,roi=ci(100*gross/cost),
            delta={k:ci(gross-cost-(g-s)) for k,(s,g) in amt.items() if k!='model'})
    return ans


def summarize(g, detailed=False):
    status = Counter()
    cash = {k:[] for k in ('A','ref',*ARMS)}
    extra = {k:[] for k in ARMS}
    examples = []
    matched = Counter()
    groups = defaultdict(list)
    for e in g:
        flag, p = e['longAudit']
        status[flag] += 1
        for k in ('A','ref'):
            cash[k].append(settle(e,e[k]))
        add = {}
        if p:
            add['allBooks'] = p['model']
            if flag=='active':
                add.update(p)
                matched['same' if p['model'][0]==p['cheapest'][0] else 'different'] += 1
            else:
                add['complement'] = p['model']
        for m in ARMS:
            if m not in add:
                cash[m].append(cash['A'][-1])
                continue
            t,price,rank = add[m]
            row = settle(e,[t])
            assert t not in e['A'] and not (row[4] and cash['A'][-1][4])
            extra[m].append(row)
            cash[m].append(settle(e,e['A']+[t]))
            if m=='model':
                groups['price_100_199' if price<200 else 'price_200plus'].append(row)
                groups['rank1_30' if rank<=30 else 'rank31plus'].append(row)
            if detailed and row[4] and m!='allBooks':
                examples.append([e['day'],e['k'],m,t,price,rank,row[4]])
        assert cash['model'][-1][2] == cash['cheapest'][-1][2]
    full = {m:totals(v) for m,v in cash.items()}
    extras = {m:totals(v) for m,v in extra.items()}
    for m in ARMS:
        for i in (1,3,4,5,9):
            assert full[m]['score'][i]==full['A']['score'][i]+extras[m]['score'][i]
    for i in (0,1,3,4,5,9):
        assert extras['allBooks']['score'][i]==extras['model']['score'][i]+extras['complement']['score'][i]
    def results(labels):
        out = {}
        for l in sorted({row[1] for row in cash['A']} if labels==1 else {row[0] for row in cash['A']}):
            rows = [r for r in extra['model'] if r[labels]==l]
            out[l] = [len(rows),sum(r[4]>0 for r in rows),sum(r[3]-r[2] for r in rows)]
        return out
    ans = dict(status=dict(status), overlap=dict(matched), full=full, extra=extras,
        splits={k:totals(v)['score'] for k,v in groups.items()},
        paired95=intervals(g,{k:cash[k] for k in ('model','A','ref','cheapest','allBooks')}),
        day=results(0),venue=results(1))
    if detailed:
        ans['hits'] = examples
    return ans


def forward(rows,emit):
    g = [e for e in rows if e['day']>=HISTORY and e['day']!='2026-12-28' and e.get('w') and e.get('pay')]
    for d,it in groupby(g,key=lambda e:e['day']):
        if d<RECENT:
            continue
        group = list(it)
        emit('longAuditHash_'+d,digest(sorted([[e['k'],e['minute'],e['A'],e['longAudit']] for e in group])))
        emit('longAudit_'+d,summarize(group,True))
    for label,test in [('history',lambda e:e['day']<RECENT),
                       ('exploration',lambda e:RECENT<=e['day']<='2027-01-01'),
                       ('since_20270103',lambda e:e['day']>=START),
                       ('current_since_20270103',lambda e:e['day']>=START and e['source']==CURRENT)]:
        batch = [e for e in g if test(e)]
        if batch:
            emit('longAudit_'+label,summarize(batch))
    emit('longAudit_complete',True)
