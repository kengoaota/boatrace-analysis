from itertools import permutations
from random import Random
from x20_podium_watch import plans,stats,report,ARMS
from x20_replay_cash import basket
from collections import Counter
import unittest
def choose(base,book,prob,pool,third):
    q={k:base for k in 'paired favorite fit fitPrice cover priceCover joint jointOutside keepLong'.split()}
    if len(pool)!=1:return q
    protect=base[1:]
    options=[t for t in book if t not in protect]
    heads={p[0] for p in protect}
    rest=[p for p in options if p[0] not in heads]
    def add(m,choices,key):
        if choices:q[m]=[min(choices,key=lambda p:(-key(p),book[p],p))]+protect
    add('favorite',options,lambda t:1/book[t])
    add('fit',options,lambda t:prob[t])
    add('fitPrice',options,lambda t:prob[t]/book[t])
    add('cover',rest,lambda t:prob[t])
    add('priceCover',rest,lambda t:prob[t]/book[t])
    # Separate the podium set from the ordering and prioritize the most likely complete set.
    mass=Counter()
    for p in sorted(book):mass[''.join(sorted(p))]+=prob[p]
    for m,opts in [('joint',options),('jointOutside',rest)]:
        available=[p for p in opts if all(sorted(p)!=sorted(k) for k in protect)]
        if available:
            lead=min(available,key=lambda t:(-mass[''.join(sorted(t))],-prob[t],t))
            q[m]=[lead]+protect
    if book[base[0]]<30:q['keepLong']=q['cover']
    assert all(len(set(v))==len(v)==3 and v[1:]==protect for v in q.values())
    return q


class Cases(unittest.TestCase):
 def test_parity(self):
    tickets=[''.join(t) for t in permutations('123456',3)]
    rng=Random(20261230)
    for j in range(1200):
        book={p:rng.randrange(15,350) for p in tickets}
        prob={p:rng.random() for p in tickets}
        base=rng.sample(tickets,3)
        held=base[:1+j%3]
        sample=choose(base,book,prob,held,None)
        q=plans(base,held,book,prob)
        for m,(k,i) in ARMS.items():
            v=sample[k]
            assert q[m]==((v,[]) if i<0 else (v[:i]+v[i+1:],[''.join(sorted(v[i]))]))
 def test_accounting(self):
    a=['123','213','416']
    q=plans(a,a,{},{})
    e=dict(day='2026-12-31',minute=8,v='01',k='01-01',w='123',pay=1800,trio=300,refund='6',protect=a)
    s=stats([(e,q),(dict(e,trio=None),q),(dict(e,void3=True,trio=0),q)])
    assert s['missingTrio']==1
    assert s['paired1']['alert']['score'][:6]==[2,2,100.,600,4200,3600]
    assert s['paired0']['alert']['score'][1]==1
    assert s['paired0']['alert']['score'][9]==300
    assert stats([])['paired']['alert']['zero10'] is None
    data={}
    report({'2026-12-30':[(e,{})]}, {},None, data.__setitem__)
    assert not data
    e.update(decision=1000,source='third_place_marginal_fallback',podiumProb={})
    report({e['day']:[(e,{'status':'alert'})]}, {(e['day'],e['k']):{'windows':{'8':{'decision':1000,'od3':{}}}}},lambda *_:{'pairedThird':a},data.__setitem__)
    assert data['podium_since_20261231']['alerts']==1
if __name__=='__main__':unittest.main()
