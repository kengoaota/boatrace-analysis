"""Outcome independence, trial cutoff and held budget for the prefix follow-up."""
import random
from itertools import permutations
from x20_prefix_methods import propose,P
from x20_prefix_controls import second_options
from x20_prefix_followup import report,choices,capture,START_TS
from x20_replay_cash import check_cash

def test_followup():
    rng=random.Random(1229)
    comb=[''.join(x) for x in permutations('123456',3)]
    pool=[];rows=[]
    for i in range(1500):
        day=['2026-12-29','2026-12-30','2026-12-31'][i%3]
        t=START_TS+(i%3-1)*86400+36000
        m=8 if i%2 else 5
        k='05-'+str(i)
        old=rng.sample(comb,1+i%3)
        core=rng.sample(comb,1+i%2)
        q={p:rng.random() for p in comb}
        prices={p:rng.choice([1,29.9,30,31,100.3]) for p in comb} if i%11 else {}
        obs=dict(decision=t,od3=prices)
        s=capture(obs,q,old)
        if day<'2026-12-30':
            assert s is None
            pool.append({'day':day})
            continue
        got=choices(core,old,[],prices,s)
        orig=second_options(core,old,[],prices,q)
        assert all(got[n]==orig[n] for n in got if n!='K3')
        first=propose(core,old,[],P[:5],None,q,{p:rng.random() for p in P},prices,None)
        assert got['second']==first['add_change2'] and got['prior']==first['add_prior']
        e=dict(day=day,k=k,v='05',decision=t,minute=m,ref=old,K3=core,extra=[],secondStudyScores=s,
            source='third_place_marginal_fallback',w=rng.choice(comb),pay=4520,refund='')
        pool.append(e)
        rows.append(dict(day=day,k=k,windows={str(m):obs}))
    out={}
    report(pool,rows,out.__setitem__)
    assert 'secondStudy_2026-12-29' not in out
    assert out['secondStudy_since_20261230']['K3']['score'][0]==1000
    assert out['secondStudy_since_20261230']['prior']['score'][3]==out['secondStudy_since_20261230']['second']['score'][3]
    for e in pool:
        if 'pay' in e:e.update(w='123',pay=3000)
    changed={}
    report(pool,rows,changed.__setitem__)
    for k,v in out.items():
        if 'Hash' in k:assert v==changed[k]
    assert check_cash()

if __name__=='__main__':
    test_followup()
    print('1500 synthetic fixtures verified')
