"""Independent diagnostic. Freeze before the Jan 3 cards; never feed WATCH.
Test two markets' relative support for the same ordered first/second pair.
Keep the A ticket list, rank31 gate, races and price per ticket identical.
"""
from collections import Counter
from itertools import groupby
from math import fsum
from x20_forward_audit_v1 import digest
from x20_rank_features import ordered, PAIRS, TRIPLES
from x20_high_payout_20270102 import totals, CURRENT
from x20_long_check_20270102 import intervals
from x20_replay_cash import settle

START = '2027-01-03'
HISTORY = '2026-12-29'
ARMS = ('rank31', 'relative', 'opposite', 'runner')


def capture(core, prob, book2, book3, locked):
    # This call takes place before the current outcome is attached.
    if not locked:
        return 'no_three_or_no_candidate', ()
    first, quote, rank = locked
    if rank < 31:
        return 'top30', ()
    assert quote >= 100 and first not in core
    keep = (first,)*4
    if not ordered(book2, PAIRS):
        return 'no_exacta_book', keep
    order = ordered(book3, TRIPLES)
    assert order[rank-1] == first and book3[first] == quote
    alternatives = [t for t in order[30:] if book3[t] >= 100 and t not in core
                    and t[:2] != first[:2]]
    if not alternatives:
        return 'no_other_pair', keep
    second = min(alternatives, key=lambda t:(-prob[t],t))
    assert (-prob[first],first) <= (-prob[second],second)

    def relative(t):
        # Normalizers cancel in the comparison within a race.
        pair = t[:2]
        marginal = fsum(1/book3[pair+c] for c in '123456' if c not in pair)
        return (1/book2[pair])/marginal

    a,b = relative(first),relative(second)
    return ('switch' if b>a else 'keep' if a>b else 'tie',
            (first, second if b>a else first, second if b<a else first, second))


def audit(group):
    common = {name:[] for name in ('A','ref',*ARMS)}
    extra = {name:[] for name in ARMS}
    flags = Counter()
    pair_cash = []
    for e in group:
        status, tickets = e['prefixTest']
        flags[status] += 1
        for m in ('A','ref'):
            common[m].append(settle(e,e[m]))
        assert len(tickets) in (0,4)
        for i,m in enumerate(ARMS):
            base = common['A'][-1]
            if not tickets:
                common[m].append(base)
                continue
            t = tickets[i]
            assert t not in e['A']
            line = settle(e,[t])
            all_t = settle(e,e['A']+[t])
            assert all_t[2] == base[2]+100 and all_t[3] == base[3]+line[3]
            extra[m].append(line)
            common[m].append(all_t)
        if status=='switch':
            pair_cash.append((extra['rank31'][-1],extra['relative'][-1]))
    full = {k:totals(v) for k,v in common.items()}
    slot = {k:totals(v) for k,v in extra.items()}
    assert len({full[k]['score'][3] for k in ARMS})==1
    assert len({slot[k]['score'][0] for k in ARMS})==1
    gains = [y[3]-x[3] for x,y in pair_cash]
    assert sum(gains)==full['relative']['score'][5]-full['rank31']['score'][5]
    paired = intervals(group,dict(model=common['relative'], **{
        k:common[k] for k in ('A','ref','rank31','opposite','runner')}))
    return dict(status=dict(flags),full=full,extra=slot,paired95=paired,
                change=dict(n=len(gains),gained=sum(y[4]>0 for x,y in pair_cash),
                            lost=sum(x[4]>0 for x,y in pair_cash),
                            net=sum(gains),withoutBestGain=sum(gains)-max([0]+gains)))


def forward(rows,emit):
    samples = [e for e in rows if e['day']>=HISTORY]
    for d,records in groupby(samples,key=lambda e:e['day']):
        group = list(records)
        emit('prefixTestHash_'+d,digest(sorted([[e['k'],e['minute'],e['A'],e['prefixTest']] for e in group])))
        usable = [e for e in group if e.get('w') and e.get('pay')]
        if usable:
            emit('prefixTest_'+d,dict(stage='prospective' if d>=START else 'exploration',
                pending=len(group)-len(usable),**audit(usable)))
    usable = [e for e in samples if e.get('w') and e.get('pay')]
    for label,test in [('exploration_through_20270102',lambda e:e['day']<START),
                       ('since_20270103',lambda e:e['day']>=START),
                       ('current_since_20270103',lambda e:e['day']>=START and e['source']==CURRENT)]:
        part = [e for e in usable if test(e)]
        if part:
            emit('prefixTest_'+label,audit(part))
    emit('prefixTest_complete',True)
