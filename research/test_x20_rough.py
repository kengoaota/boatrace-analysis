"""Pure synthetic inputs only. Zero saved race decisions."""
from x20_rough_forward import predict,digest,evaluate,report
from x20_skip_control import tickets

def check():
    prices=dict.fromkeys(tickets(),22.)
    prices.update({'123':15.,'514':30.,'516':35.,'156':31.,'513':30.1,'562':90.})
    pairs=['15','23','24','26','34']
    test=lambda x:predict(x,pairs,'46')
    f=test(prices)
    assert f['status']=='alert' and f['picks']==['514','516','513']
    assert test(dict(prices,**{'123':14.9}))['status']=='below_floor'
    assert test({'123':50.})['status']=='missing_odds'
    assert test(None)['status']=='missing_odds'
    assert predict(prices,None,'46')['status']=='missing_rankings'
    assert test(dict.fromkeys(tickets(),25.))['status']=='insufficient_pool'
    e=dict(k='test',day='2026-12-30',v='V',minute=8,protect=['124'],K3=['124'],ref=['124'],
           source='third_place_marginal_fallback',w='514',pay=3050,refund='')
    b=dict(e,w='516',pay=2990)
    assert digest([(e,f)])==digest([(b,f)])
    assert evaluate([(b,f)])['picks']['high']==0
    r=evaluate([(dict(e,w='321',refund='4'),f)])['picks']
    assert r['amounts'][1:7]==[0,0.,300,100,-200,33.33] and r['amounts'][9]==100
    o=dict(decision=520,od3=prices,pairs=pairs,t='46')
    source={(e['day'],e['k']):dict(cut=1000,windows={'8':o})}
    out={}
    report([dict(e,day='2026-12-29'),e],source,out.__setitem__)
    assert out['rough15_since_20261230']==out['rough15_current_since_20261230']
    assert out['rough15_since_20261230']['picks']['high']==1
    assert out['rough15Replay_2026-12-30'][0][3][0]=='514'
    assert 'rough15_2026-12-29' not in out
    print('OK. 15x floor, 30x eligibility, reverse keeps third, missing data, cash, dates, outcome-free digest')
if __name__=='__main__':check()
