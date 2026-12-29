"""Boundary and reference checks using synthetic combinations only."""
from random import Random
from x20_rough_slots import design,cause,frontier
from x20_rough_mix import mix
from x20_rough_forward import predict
from x20_skip_control import tickets

def run():
    gen=Random(261229);pool=sorted(tickets())
    for _ in range(200):
        q={p:gen.randint(150,1200)/10 for p in pool}
        pairs=gen.sample(sorted(set(t[:2] for t in q)),5)
        t=gen.sample('123456',2)
        base=gen.sample(pool,gen.randint(1,3))
        choices=design(q,pairs,t,base[:1],base)
        f=predict(q,pairs,t)
        assert choices['tri']==f['picks']
        assert choices['cap3']==mix(base,f['picks'],base)['cap3']
        for k,a in choices.items():
            assert len(set(a))==len(a)==3
            if k in ('pairSpread','thirdSpread','winnerSpread','bothWays','newWay','third1','floor20'):
                assert a[:len(base)]==base
            if k=='guard':
                assert all(x in a for x in base if q[x]>=100)
    assert not design(None,pairs,t,base[:1],base)
    assert not design({'123':120},pairs,t,base[:1],base)
    assert not design(dict(q,**{'123':14.9}),pairs,t,base[:1],base)
    for w,expected in [('123','hit'),('124','thirdOnly'),('213','swap12Only'),
        ('214','swap12AndThird'),('132','otherPermutation'),('453','sameThirdOtherPair'),('456','otherPairAndThird')]:
        assert cause(w,['123'])==expected
    assert frontier('514',['15'],'42',29.9)=='quotedUnder30'
    assert frontier('514',['15'],'42',30)=='inPool'
    assert frontier('514',['15'],'62',30)=='thirdOutsideTwo'
    assert frontier('514',['51'],'42',30)=='notReversedPair'
    print('OK: 200 same-budget controls, ordering, sparse inputs and miss labels')
if __name__=='__main__':run()
