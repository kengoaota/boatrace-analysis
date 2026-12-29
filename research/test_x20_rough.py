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
    assert out['roughMix_since_20261230']['stack'][1]==1
    from x20_rough_mix import display
    assert '1/1R' in display(e['day'],[(e,f)],out['roughMix_since_20261230'])
    assert '該当なし' in display(e['day'],[],out['roughMix_since_20261230'])
    assert out['roughFull_since_20261230']==out['roughMix_since_20261230']
    assert out['roughMix_since_20261230']['cap3'][3]==300
    assert out['roughMix_since_20261230']['stack'][3]==400
    from x20_rough_now import forecast,active,ranks,odds,JST,datetime,timedelta
    from unittest.mock import patch
    cut=datetime(2026,12,30,12,0,tzinfo=JST)
    assert not active(cut,cut) and not active(cut,cut-timedelta(minutes=3))
    assert active(cut,cut-timedelta(minutes=8)) and not active(cut,cut-timedelta(minutes=9))
    assert forecast('01-01',cut,cut,'','') is None
    at=cut-timedelta(minutes=8)
    doc=dict(key='01-01',status='saved',retrospective=False,cutoff=cut.isoformat(),
        calculated_at=at.isoformat(),model='X20_60d_venue_frozen',probabilities=[1/120]*120)
    g=dict(doc,ranked_boats=[4,6])
    assert ranks(doc,g,'01-01',cut,at.timestamp())[1]=='46'
    qtime=(cut-timedelta(minutes=15)).isoformat()
    page=dict(status='saved',deadline=cut.isoformat(),fetched_at=qtime,publisher_at=qtime,odds=prices)
    raw=dict(deadline=cut.isoformat(),pages=dict(odds3t=page))
    assert odds(raw,cut,at.timestamp())==prices
    def inputs(head,path):
        if 'schedule' in path:return {'races':{'01-01':{'deadline_jst':'12:00'}}}
        if 'timed' in path:return raw if head>at.timestamp() else {}
        if 'x20_predictions' in path:return doc
        if '/predictions/' in path:return g
        raise AssertionError('unexpected source')
    with patch('x20_rough_now.revision',side_effect=lambda h,a:a),patch('x20_rough_now.load',side_effect=inputs):
        result=forecast('01-01',cut,cut-timedelta(minutes=5),'','')
        assert result['minute']==8 and result['forecast']['status']=='missing_odds'
        g['calculated_at']=(at+timedelta(minutes=1)).isoformat()
        late=forecast('01-01',cut,cut-timedelta(minutes=5),'','')
        assert late['minute']==5 and late['forecast']['status']=='alert'
    print('OK. 15x floor, 30x eligibility, reverse keeps third, missing data, cash, dates, outcome-free digest')
if __name__=='__main__':check()
