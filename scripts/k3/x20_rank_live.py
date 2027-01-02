"""Forward-only A + rank31 trifecta. The decision has no outcome inputs."""
from itertools import permutations
from math import isfinite
from x20_replay_cash import settle

START = '2027-01-02'
KEY = 'xRank31'
RULE = 'A-100x-rank31-v1'
TRIPLES = frozenset(''.join(t) for t in permutations('123456',3))


def proposal(base, prob, odds):
    # Keep A, then take the highest-probability unheld 100x+ order BEFORE
    # testing its full-book T-15 rank. A rejected ticket is never replaced.
    if not base or not set(base) <= TRIPLES or len(set(base)) != len(base):
        return None
    z = dict(p=list(base), u=[], rule=RULE, baseN=len(base), reason='missing_book', quotes=[])
    if not odds or odds.keys()!=TRIPLES or not all(isfinite(q) and q>=1 for q in odds.values()):
        return z
    order = sorted(odds,key=lambda t:(odds[t],t))
    ranks = {t:i for i,t in enumerate(order,1)}
    pool = [t for t in order if odds[t]>=100 and t not in base]
    z['reason'] = 'no_target'
    if pool:
        t = min(pool,key=lambda t:(-prob[t],t))
        if ranks[t] >= 31:
            z['p'].append(t)
            z['reason'] = 'added'
        else:
            z.update(reason='top30',rejectedRank=ranks[t])
    z['quotes'] = [[odds[t],ranks[t]] for t in z['p']]
    return z


def grade(row,z):
    if ('result' in z or z.get('cancelled') or z.get('rule')!=RULE or not z.get('live')
            or row.get('w') not in TRIPLES or not row.get('pay') or row['pay']<=0):
        return
    def total(picks):
        _,_,stake,gross,prize,refund = settle(row,picks)
        return dict(result=[int(prize>0),stake,gross],refund=refund)
    tickets = z['p']
    n = z['baseN']
    base = total(tickets[:n])
    whole = total(tickets)
    if len(tickets)>n:
        extra = total(tickets[n:])
        assert all(whole['result'][i]==base['result'][i]+extra['result'][i] for i in range(3))
        assert whole['refund']==base['refund']+extra['refund']
        z['extraScore'] = extra
    z.update(whole,baseScore=base)


def breakdown(batch,metrics):
    valid = [z for z in batch if not z.get('cancelled')]
    added = [z for z in valid if z['reason']=='added']
    return dict(base=metrics([z.get('baseScore',{}) for z in valid]),
                extra=metrics([z.get('extraScore',{}) for z in added]),
                cancelled=len(batch)-len(valid))
