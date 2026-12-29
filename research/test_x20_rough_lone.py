"""Regression tests with artificial pre-decision books. No stored live predictions."""
from random import Random
from x20_rough_lone import NAMES,portfolios
from x20_rough_forward import predict
from x20_rough_mix import mix
from x20_skip_control import tickets

def run():
    r=Random(9916);pool=sorted(tickets())
    for _ in range(240):
        q={p:r.randint(150,900)/10 for p in pool}
        pairs=r.sample(sorted(set(t[:2] for t in q)),5)
        t=r.sample('123456',2)
        base=r.sample(pool,r.randint(1,3))
        rev=predict(q,pairs,t)['picks']
        old=mix(base,rev,base)
        z=portfolios(base,rev,q,pairs,t)
        assert set(z)==set(NAMES)
        assert all(len(set(v))==len(v)==3 for v in z.values())
        assert old['cap3']==z['cap3'] and old['tri']==z['tri']
        if len(base)>1:
            assert all(z[k]==old['cap3'] for k in NAMES if k!='tri')
        else:
            assert z['lone']==rev
            assert z['loneHigh' if q[base[0]]>=30 else 'loneLow']==rev
            for k,v in z.items():
                if k.startswith('outside'):
                    assert v[:2]==rev[:2] and v[2][1]+v[2][0] not in pairs and q[v[2]]>=30
    assert not portfolios(base,rev,None,pairs,t)
    assert not portfolios(base,rev,dict(q,**{'123':14.9}),pairs,t)
    print('OK: 240 predecision comparisons, same width, budget and book gates, outside-pair controls')
if __name__=='__main__':run()

def trial():
    from x20_rough_forward import report
    from x20_rough_slot_watch import digest,select
    prices=dict.fromkeys(tickets(),22.)
    prices.update({'123':15.,'514':30.,'324':31.,'326':32.,'516':35.,'513':37.})
    pairs=['15','23','24','26','34']
    o=dict(decision=520,od3=prices,pairs=pairs,t='46')
    b=predict(prices,pairs,'46')
    e=dict(k='01-01',day='2026-12-30',v='01',minute=8,protect=['125'],K3=['125'],ref=['125'],
        source='third_place_marginal_fallback',w='516',pay=3050,refund='')
    q=select(b,e['protect'],o)
    assert q['cap3']==['125','514','324'] and q['pairedThird']==['125','514','516']
    assert q['lone']==['514','324','326']
    assert digest([(e,'alert',q)])==digest([(dict(e,w='123',pay=500),'alert',q)])
    src={(e['day'],e['k']):dict(cut=1000,windows={'8':o})}
    m=dict(e,k='01-02',w='423',pay=800,refund='5',minute=5,source='old')
    src[m['day'],m['k']]=dict(cut=1000,windows={'5':dict(o,decision=700,od3={})})
    z={}
    report([dict(e,day='2026-12-29'),e,m],src,z.__setitem__)
    a=z['roughSlot_since_20261230'];c=z['roughSlot_current_since_20261230']
    assert a['pairedThird']['alert'][:7]==[1,1,100.,300,3050,2750,1016.67]
    assert a['cap3']['alert']==z['roughMix_since_20261230']['cap3']
    assert a['cap3']['whole']==z['roughFull_since_20261230']['cap3']
    assert a['pairedThird']['whole'][:7]==[2,1,50.,400,3150,2750,787.5]
    assert a['pairedThird']['vsCap']==[1,1,0,1,0,3050]
    assert c['pairedThird']['whole'][0]==1 and c['pairedThird']['noBestGain']=={'day':0,'v':0}
    assert not any('2026-12-29' in k for k in z)
    print('OK: 8/5, pre-period exclusion, refunds, hit/coverage denominators, dependency-free digest, same reference')
if __name__=='__main__':trial()
