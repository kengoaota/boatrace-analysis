"""Unit tests only. No repository data or live forecasts are written."""
import os,json,tempfile
from pathlib import Path
import x20_skip_signal as s
import x20_skip_weather as wx
import x20_prefix_followup as prev
import x20_skip_summary as ui
def tests():
    day='2099-01-01'
    cut=wx.instant(day+'T12:00:00+09:00')
    at=cut-480
    p={'deadline':day+'T12:00:00+09:00','fetched_at':day+'T11:50:00+09:00','status':'saved','preview':{'weather':{'wind_m_s':5,'wave_cm':1},'weather_source_label':'水面気象情報　1R時点'}}
    raw={'pages':{'beforeinfo':p}}
    key='01-03'
    v=wx.parse(raw,day,key,at)
    assert v and v[5]=='1R'
    assert not wx.parse(raw,day,'01-04',at)
    assert not wx.parse(raw,day,'01-01',at)
    assert not wx.latest([v],cut,at-1)
    assert not wx.latest([v],cut+1,at)
    assert wx.latest([v],cut,at)==v
    p['preview']['weather_source_label']='水面気象情報 11:59現在'
    assert wx.parse(raw,day,key,at) is None
    p['preview']['weather_source_label']='水面気象情報 11:42現在'
    assert wx.parse(raw,day,key,at)[5]=='11:42'
    card={str(i):[5.9,33,'B1',32,50] for i in range(1,7)}
    assert s.decide(card,v)['status']=='normal'
    card['1'][3]=28
    assert s.decide(card,v)['status']=='skip'
    assert s.decide(card,None)['status']=='unknown' and s.decide(None,v)['status']=='unknown'
    obs=dict(decision=at,od3=None,entry=card,t=['3','4'],pairs=['12','21','13','31','23'])
    card['1']=[2,5,'B2',19,30]
    e=dict(day=day,k=key,v='01',minute=8,decision=at,ref=['123'],K3=['123'],extra=[],secondStudyScores={},bucket='early',source='third_place_marginal_fallback',pairs=obs['pairs'],w='123',pay=3000,pay2=750,refund='')
    rows=[dict(day=day,k=key,windows={'8':obs},cut=cut)]
    log={}
    emit=log.__setitem__
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        f=Path(tmp)/'input'
        Path(str(f)+'.audit.json').write_text(json.dumps({'surface':{key:[v]}}))
        meta={day:dict(path=str(f),stats={'scheduled':1})}
        os.environ['GITHUB_STEP_SUMMARY']=tmp+'/summary.md'
        controls=prev.report([e],rows,emit)
        s.forward(controls,rows,meta,emit)
        assert log['skip_'+day]['skip']['rough']==[1,1,100.]
        assert log['skip_'+day]['retained']['protect'][2] is None
        assert '見送り推奨' in Path(tmp+'/summary.md').read_text()
        before=log['skipHash_'+day]
        e.update(w='546',pay=2990,pay2=380,refund='1')
        s.forward(controls,rows,meta,emit)
        assert log['skipHash_'+day]==before
        assert log['skip_'+day]['skip']['rough']==[1,0,0.]
        assert log['skip_'+day]['skip']['protect'][1:6]==[0,0.,100,100,0]
        s.forward({},[],meta,emit)
        assert log['skip_'+day]['skip']['rough']==[0,0,None]
    assert s.classify(None,[v],cut,8,s.models())['weather']['status']=='unknown'
    assert s.classify(card,[],cut,8,s.models())['weather']['prob'] is None
    assert s.classify(card,[v],cut,8,s.models())['weather']['status']=='skip'
    print('OK: observation age, time, no future, missing, refund, labels, empty, summary, hash independent of results')
if __name__=='__main__':tests()
