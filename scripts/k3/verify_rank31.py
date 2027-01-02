"""Boundary and end-to-end checks. No actual forecast files are touched."""
import json,os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import publish_k3 as app
import x20_rank_live as rule
import x20_live_rules as live


def run():
    pool=sorted(rule.TRIPLES)
    odds={t:float(70+i) for i,t in enumerate(pool)}
    prob={t:1. for t in pool}
    core=[pool[0],pool[1]]
    z=rule.proposal(core,prob,odds)
    assert z['p']==core+[pool[30]] and z['quotes'][-1]==[100.,31]
    assert rule.proposal(core,prob,{})['p']==core
    assert rule.proposal(core,prob,{t:1 for t in pool})['reason']=='no_target'
    assert rule.proposal(core,prob,{t:q for t,q in odds.items() if t!=pool[2]})['reason']=='missing_book'
    odds[pool[29]]=100.
    veto=rule.proposal(core,prob,odds)
    assert veto['reason']=='top30' and veto['p']==core and veto['rejectedRank']==30
    row=dict(cut=600,release=live.VERSION,rankRelease=rule.RULE,methods={})
    live.freeze(row,8,{rule.KEY:z},480,'a')
    assert not row['methods']
    live.freeze(row,8,{rule.KEY:z},120,'a')
    saved=row['methods'][rule.KEY]
    race=dict(w=pool[30],pay=None,day=rule.START,v='03',refund='')
    rule.grade(race,saved)
    assert 'result' not in saved
    rule.grade(dict(race,pay=12450),saved)
    assert saved['result']==[1,300,12450] and saved['extraScore']['result']==[1,100,12450]
    rule.grade(dict(race,pay=13000),saved)
    assert saved['result'][2]==12450
    ret=dict(rule.proposal(['124'],prob,odds),live=True)
    rule.grade(dict(race,w='356',pay=990,refund='1'),ret)
    assert ret['result'][0]==0 and ret['result'][2]==ret['refund']==100
    d=rule.START
    cut=int(datetime.fromisoformat(d+'T17:00:00+09:00').timestamp())
    def item(k,missing=False):
        o=dict(entry=None,ex=None,od2={},od3=odds,ax=None,t='46',file=False,explicit=False,mode=live.CURRENT)
        windows={str(m):dict(o,decision=cut-m*60,pairs=None if missing and m==8 else ['15','23','24','26','34']) for m in (8,5)}
        return dict(k=k,day=d,cut=cut,v=k[:2],kind='saved',windows=windows,w='',pay=None,pay2=None,settled=None,refund='',trio=None)
    records=[item('01-01'),item('02-01',True),item('03-01'),item('04-01')]
    for o in records[2]['windows'].values():o['od3']={}
    here=Path.cwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            path=Path('published')/d/'x20.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(day=d,version=1,races={'04-01':dict(cut=cut,methods={},release=live.VERSION)})))
            def test(at):
                with patch.object(app,'run',return_value=records),patch.object(app.time,'time',return_value=at):
                    app.publish(d)
                return json.loads(path.read_text())
            a=test(cut-480)
            def ticket(data,k):
                return data['races'][k]['methods'].get(rule.KEY)
            first=ticket(a,'01-01')
            assert first['m']==8 and not ticket(a,'02-01') and not ticket(a,'04-01')
            assert ticket(a,'03-01')['reason']=='missing_book'
            records[0]['windows']['5']['od3']={}
            b=test(cut-298)
            assert ticket(b,'01-01')==first and ticket(b,'02-01')['m']==5
            records[0].update(w=first['p'][0],pay=5500,pay2=810,trio=360,settled=cut+10)
            records[1]['cancelled']=True
            records.append(item('05-01'))
            c=test(cut+60)
            assert ticket(c,'01-01')['result'][0]==1 and ticket(c,'02-01')['cancelled']
            assert not ticket(c,'05-01') and not ticket(c,'04-01')
            s=c['primary']['methods'][rule.KEY]
            assert s['all']['graded']==s['all']['hits']==s['cancelled']==s['all']['pending']==1
            assert test(cut+90)==c
        finally:
            os.chdir(here)
    print('REP rank31_live true')
if __name__=='__main__':run()
