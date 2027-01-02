"""Rank split found in exploration on Jan 2. Forward evaluation starts Jan 3.
Keep every A ticket. No ex-post rank, payouts or outcomes enter the choices.
"""
from collections import Counter
from itertools import groupby
from x20_forward_audit_v1 import digest
from x20_high_payout_20270102 import totals, START, CURRENT, HISTORY, RECENT
from x20_long_check_20270102 import intervals
from x20_replay_cash import settle

ARMS = ('gated', 'any', 'gated31', 'any31', 'priceControl', 'anyPriceControl')


def decisions(record):
    label, options = record
    if not options:
        return {}
    # Pick the most probable A-unheld 100x+ ticket first. Never re-pick after screening.
    t, price, rank = options['model']
    assert price >= 100 and 1 <= rank <= 120
    held = label == 'active'
    a = {'any':t}
    if held:
        a['gated'] = t
    if rank > 30:
        a.update(any31=t, anyPriceControl=options['cheapest'][0])
        if held:
            a.update(gated31=t, priceControl=options['cheapest'][0])
    return a


def compare(batch, detail=False):
    full = {m:[] for m in ('A','ref',*ARMS)}
    extra = {m:[] for m in ARMS}
    dropped = {'gated':[], 'any':[]}
    groups = Counter()
    for e, plan in batch:
        groups[e['longAudit'][0]] += 1
        for b in ('A','ref'):
            full[b].append(settle(e,e[b]))
        for m in ARMS:
            row = full['A'][-1]
            if m in plan:
                t = plan[m]
                assert t not in e['A']
                x = settle(e,[t])
                extra[m].append(x)
                if m in dropped and m+'31' not in plan:
                    dropped[m].append(x)
                row = settle(e,e['A']+[t])
                assert row[2]==full['A'][-1][2]+100 and row[3]==full['A'][-1][3]+x[3]
            full[m].append(row)
        for m,c in [('gated31','priceControl'),('any31','anyPriceControl')]:
            assert full[m][-1][2]==full[c][-1][2]
    a = {m:totals(v) for m,v in full.items()}
    b = {m:totals(v) for m,v in extra.items()}
    rm = {m:totals(v) for m,v in dropped.items()}
    for k in dropped:
        for i in (0,1,3,4,5,9):
            assert b[k]['score'][i]==b[k+'31']['score'][i]+rm[k]['score'][i]
    for k in ARMS:
        for i in (1,3,4,5,9):
            assert a[k]['score'][i]==a['A']['score'][i]+b[k]['score'][i]
    out = dict(counts=dict(groups),full=a,extra=b,dropped=rm)
    if detail:
        out['byVenue'] = {v:{m:[len(piece),sum(r[4]>0 for r in piece),sum(r[3]-r[2] for r in piece)]
                          for m in ('gated31','any31','any') for piece in [[r for r in extra[m] if r[1]==v]]}
                          for v in sorted({r[1] for r in full['A']})}
    else:
        rows = [e for e,_ in batch]
        out['paired95'] = {m:intervals(rows,dict(model=full[m], **{k:full[k] for k in others}))
                         for m,others in [('gated31',('A','ref','gated','priceControl','any31')),
                                          ('any31',('A','ref','any','anyPriceControl','gated31')),
                                          ('any',('A','ref','gated'))]}
    return out


def forward(rows,emit):
    plans = [(e, decisions(e['longAudit'])) for e in rows if e['day'] >= HISTORY and e['day']!='2026-12-28']
    g = [(e,p) for e,p in plans if e.get('w') and e.get('pay')]
    for d,it in groupby(plans,key=lambda x:x[0]['day']):
        if d<RECENT:
            continue
        part = list(it)
        emit('rankTailHash_'+d,digest(sorted([[e['k'],e['minute'],e['A'],p] for e,p in part])))
        graded = [(e,p) for e,p in part if e.get('w') and e.get('pay')]
        emit('rankTailPending_'+d,len(part)-len(graded))
        if graded:
            emit('rankTail_'+d,compare(graded,True))
    for label,test in [('history',lambda e:e['day']<RECENT),
                       ('exploration',lambda e:RECENT<=e['day']<='2027-01-01'),
                       ('current_exploration',lambda e:RECENT<=e['day']<='2027-01-01' and e['source']==CURRENT),
                       ('since_20270103',lambda e:e['day']>=START),
                       ('current_since_20270103',lambda e:e['day']>=START and e['source']==CURRENT)]:
        batch = [(e,p) for e,p in g if test(e)]
        if batch:
            emit('rankTail_'+label,compare(batch))
    emit('rankTail_complete',True)
