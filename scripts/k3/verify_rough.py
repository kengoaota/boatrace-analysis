"""Run the live publisher on artificial records in an isolated directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datetime import datetime
import json, os
import rough_three as rule
import publish_k3 as app

def check():
    prices=dict.fromkeys(rule.BOOK,22.)
    prices.update({'123':15.,'514':30.,'324':31.,'326':32.,'516':35.,'513':37.,'562':90.})
    pairs=['15','23','24','26','34']
    def test(q):
        return rule.select(['125'],['125'],False,pairs,'46',q,dict.fromkeys(rule.BOOK,1.))
    p=test(prices)
    assert p['p']==['125','514','516'] and p['paired'] and p['mode']=='alert'
    assert test(dict(prices,**{'123':14.9}))['mode']=='normal'
    assert test(dict(prices,**{'516':29.9}))['p']==['125','514','324']
    assert test({'123':70.})['mode']=='missing' and test(None)['p']==['125']
    assert test(dict.fromkeys(rule.BOOK,22.))['mode']=='insufficient'
    assert rule.select([],[],False,pairs,'46',prices,{}) is None
    day=rule.START
    cut=int(datetime.fromisoformat(day+'T12:00:00+09:00').timestamp())
    def make(key,backup=False):
        windows={str(m):dict(decision=cut-m*60,entry=None,ex=None,od2={},od3=prices,ax=None,
            pairs=None if backup and m==8 else pairs,t='46',file=False,explicit=False,
            mode='third_place_marginal_fallback') for m in (8,5)}
        return dict(day=day,k=key,v='01',cut=cut,windows=windows,kind='saved',w='',pay=None,
            pay2=None,refund='',trio=None,settled=None)
    feed=[make('01-01'),make('01-02',True)]
    def run(t):
        with patch.object(app,'run',return_value=feed),patch.object(app.time,'time',return_value=t):
            app.publish(day)
        return json.loads((Path('published')/day/'x20.json').read_text())['races']
    original=os.getcwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            a=run(cut-480)
            first=a['01-01']['methods'][rule.KEY]
            assert first['mode']=='alert' and first['m']==8 and len(first['p'])==3
            assert rule.KEY not in a['01-02']['methods']
            feed[0]['windows']['5']['od3']=dict(prices,**{'123':8.})
            b=run(cut-300)
            assert first==b['01-01']['methods'][rule.KEY] and 'result' not in first
            assert b['01-02']['methods'][rule.KEY]['m']==5
            feed.append(make('01-03'))
            feed[0].update(w=first['p'][0],pay=3050,pay2=800,settled=cut+60)
            other=b['01-02']['methods'][rule.KEY]['p']
            lane=other[0][0]
            miss=next(s for s in sorted(rule.BOOK) if s not in other and lane not in s)
            feed[1].update(w=miss,pay=850,pay2=370,settled=cut+60,refund=lane)
            c=run(cut+61)
            assert rule.KEY not in c['01-03']['methods']
            z=c['01-01']['methods'][rule.KEY]
            assert z['result']==[1,300,3050] and z['high'] and z['p']==first['p']
            y=c['01-02']['methods'][rule.KEY]
            assert not y['high'] and y['result']==[0,300,y['refund']] and y['refund']>0
            assert c==run(cut+80)
            for minute in (8,5):
                empty=dict(cut=cut,methods={'K3':{'m':minute,'live':True}})
                rule.freeze(day,empty,minute,p,cut-120)
                rule.freeze('2026-12-29',empty,minute,p,cut-250)
                assert rule.KEY not in empty['methods']
        finally:
            os.chdir(original)
    print('REP rough_live_check true')
if __name__=='__main__':check()
