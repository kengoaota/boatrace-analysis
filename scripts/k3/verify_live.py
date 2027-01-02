"""Live-only lock, compatibility, subset and settlement checks on synthetic races."""
import json,os
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import publish_k3 as app
import x20_live_rules as live

def run():
    d=live.START
    cut=int(datetime.fromisoformat(d+'T17:00:00+09:00').timestamp())
    x=dict(mode='alert',min15=15.,baseN=2,p=['123','514','516'])
    mix=live.mix(x,{'123':30},{})
    assert (mix['p'],mix['u'],mix['e'])==(['516'],['123'],['51'])
    # First and second cover the same three, in a different order.
    t=live.mix(dict(x,p=['123','213','516']),{'123':19},{})
    assert (t['p'],t['u'],t['e'])==(['516'],['123'],['21'])
    b=live.mix(dict(x,p=['123','324','516']),{'123':29.9},{})
    assert b['p']==['123','324','516'] and not b['e'] and not b['u']
    f=live.mix(dict(x,baseN=1),{'123':30,'312':25,'514':31,'516':32,'345':28},
               {'123':.01,'312':.05,'514':.2,'516':.2,'345':.08})
    assert f['u']==['345']
    e=dict(day=d,v='01',w='516',pay=4200,pay2=750,trio=500,refund='')
    z=dict(mix,live=True)
    live.grade(e,live.MIX,z)
    assert z['result']==[1,300,4950] and z['refund']==0
    live.grade(dict(e,pay=99999),live.MIX,z)
    assert z['result']==[1,300,4950]
    z=dict(mix,live=True)
    live.grade(dict(e,trio=None),live.MIX,z)
    assert 'result' not in z
    live.grade(dict(e,w='432',refund='5'),live.MIX,z)
    assert z['result']==[0,300,200] and z['refund']==200
    z=dict(mix,live=True)
    live.grade(dict(e,w='312',trio=0),live.MIX,z)
    assert z['result']==[0,300,100] and z['refund']==100
    z=dict(mix,live=True)
    live.grade(dict(e,w='312',trio=670),live.MIX,z)
    assert z['result']==[1,300,670]
    row=dict(cut=cut,methods={},release=live.VERSION)
    live.freeze(row,5,{live.MIX:mix},cut-120,'abc')
    assert not row['methods']
    old=dict(p=['15','16'],u=[],at=cut-478,m=8,live=True)
    market=dict.fromkeys(live.P3,26.)
    market.update({'123':15.,'514':30.,'324':31.,'326':32.,'516':35.,'513':37.,'562':90.})
    def item(k,missing=False):
        o=dict(entry=None,ex=None,od2={},od3=market,ax=None,t='46',
               file=False,explicit=False,mode=live.CURRENT)
        windows={str(m):dict(o,decision=cut-m*60,pairs=None if m==8 and missing else ['15','23','24','26','34']) for m in (8,5)}
        return dict(k=k,day=d,cut=cut,v=k[:2],kind='saved',windows=windows,w='',pay=None,pay2=None,settled=None,refund='',trio=None)
    records=[item('01-01'),item('02-02',True),item('03-03'),item('04-04')]
    here=Path.cwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            out=Path('published')/d/'x20.json'
            out.parent.mkdir(parents=True)
            out.write_text(json.dumps(dict(day=d,version=1,races={'03-03':dict(cut=cut,methods={live.PAIR:old},done=True)})))
            def test(at):
                with patch.object(app,'run',return_value=records),patch.object(app.time,'time',return_value=at):
                    app.publish(d)
                return json.loads(out.read_text())
            a=test(cut-480)
            first=a['races']['01-01']['methods']
            assert first[live.PAIR]['mass']>=.8 and first[live.MIX]['points']==3
            assert first[live.PAIR]['m']==8 and first[live.MIX]['m']==8
            assert live.PAIR not in a['races']['02-02']['methods']
            assert a['races']['03-03']['methods']=={live.PAIR:old}
            records[0]['windows']['5']['od3']={}
            b=test(cut-299)
            assert b['races']['01-01']['methods']==first
            assert all(b['races']['02-02']['methods'][k]['m']==5 for k in live.RULES)
            assert b['primary']['methods'][live.PAIR]['all']['saved']==3
            records.append(item('05-05'))
            records[0].update(w='516',pay=4200,pay2=750,trio=500,settled=cut+30)
            c=test(cut+60)
            assert c['races']['05-05']['methods']=={}
            for k in live.RULES:
                m=c['primary']['methods'][k]['all']
                assert m['pending']==2 and m['graded']==1
            assert test(cut+90)==c
        finally:os.chdir(here)
    print('REP mixed_exacta_live true')
if __name__=='__main__':
    run()
    import verify_rank31
    verify_rank31.run()
