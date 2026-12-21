"""Offline tests for deadline-first collection and independent publishing."""
import ast,sys,tempfile
from datetime import datetime,timedelta
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fast_live import SLOTS,LIMITS,group,eligible,record,JST,read
from model.runtime import audit
assert set(SLOTS)=={15,9,8}
assert all('odds3f' in SLOTS[n] and 'odds3t' in SLOTS[n] for n in SLOTS)
assert group('odds3f')!=group('odds3t')!=group('beforeinfo')
assert group('odds3f')!=group('racelist') and LIMITS['odds3f']>=3
now=datetime.now(JST).replace(second=0,microsecond=0)
cutoff=now+timedelta(minutes=8)
planned=cutoff-timedelta(minutes=8)
def page(t): return {'status':'saved','fetched_at':t.isoformat(),'publisher_at':planned.isoformat()}
assert eligible(page(planned),planned,cutoff)
assert not eligible(page(planned-timedelta(seconds=1)),planned,cutoff)
assert not eligible(page(planned+timedelta(seconds=56)),planned,cutoff)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/now.date().isoformat()
    key='19-01'; p={'odds3f':page(planned)}
    record(root,now.date(),key,cutoff,8,p,[])
    file=root/'timed'/key/f'{cutoff:%H%M}-08.json'
    assert read(file)['status']=='partial'
    p['odds3t']=page(planned);p['beforeinfo']=page(planned);p['odds2tf']=page(planned)
    record(root,now.date(),key,cutoff,8,p,[])
    assert read(file)['status']=='complete'
    assert read(file)['publisher_skew_seconds']==0
    from collect_live import write_json
    write_json(root/'collection_policy.json',{'version':'deadline-first-v1','slots':SLOTS})
    a=audit(root,{key:{'deadline_jst':cutoff.strftime('%H:%M'),'status':'scheduled'}},{})
    assert set(a['slots'])=={'20','15','10','8'}
    assert 'odds3f' in a['coverage']['20']['by_page']
    write_json(root/'collection_policy.json',{'version':'exhibition-first-v3','slots':SLOTS})
    a=audit(root,{key:{'deadline_jst':cutoff.strftime('%H:%M'),'status':'scheduled'}},{})
    assert set(a['slots'])=={'20','15','10','8'}
    assert set(a['coverage']['10']['by_page'])=={'odds3f','odds3t','beforeinfo'}
    write_json(root/'collection_policy.json',{'version':'current','slots':SLOTS,'required_pages':SLOTS})
    a=audit(root,{key:{'deadline_jst':cutoff.strftime('%H:%M'),'status':'scheduled'}},{})
    assert set(a['slots'])=={'15','9','8'}
    assert set(a['coverage']['9']['by_page'])==set(SLOTS[9])
    assert set(a['coverage']['8']['by_page'])==set(SLOTS[8])
# Ensure the collector itself does not import prediction, scoring or subprocess.
tree=ast.parse((Path(__file__).resolve().parents[1]/'fast_live.py').read_text())
for n in ast.walk(tree):
    if isinstance(n,ast.Import): assert all(not x.name.startswith(('model','subprocess')) for x in n.names)
    if isinstance(n,ast.ImportFrom): assert not (n.module or '').startswith(('model','subprocess'))
print('PASS: active slots, isolated request pools, strict timing, partial records and audit compatibility')

source=(Path(__file__).resolve().parents[1]/'fast_live.py').read_text()
assert source.index('in sorted(\n                due,') < source.index('for key,row,deadline in entries:') < source.index('if reference_pending and not (now.time()<time(8) and entries)')
print('PASS: timed requests first, entry collection before nonessential reference odds')

from fast_live import flexible_saved,admission_limit
v={'status':'saved','deadline':cutoff.isoformat(),'fetched_at':(cutoff-timedelta(minutes=3)).isoformat(),'preview':{'boats':[{'boat':i,'exhibition_time':6.8} for i in range(1,7)]}}
assert flexible_saved(v,cutoff,cutoff-timedelta(minutes=2))
assert not flexible_saved(v,cutoff,cutoff)
assert not flexible_saved(v,cutoff,cutoff-timedelta(minutes=4))
busy=[('slot','a'),('slot','b'),('reference','c')]
assert not admission_limit('odds3f',('slot','d'),busy,False)
assert admission_limit('exhibition',('exhibition','d'),busy,False)
assert not admission_limit('exhibition',('exhibition','d'),busy,True)
assert source.index("submit('exhibition',ident") < source.index("submit('schedule',('schedule',)")
print('PASS: reserved exhibition capacity, flexible pre-cutoff validation and exhibition-first ordering')

# Result queue reservation within existing 4-request cap (no extra traffic).
assert not admission_limit('odds3f',('slot','d'),[('slot','a'),('reference','b')],False,True)
assert admission_limit('result',('result','c'),[('slot','a'),('reference','b')],False,True)
assert admission_limit('exhibition',('exhibition','d'),[('slot','a'),('reference','b'),('result','c')],False,True)
assert not admission_limit('result',('result','c'),[('slot','a'),('reference','b'),('exhibition','d')],True,True)
assert source.index("submit('result',ident,save_result_detail") < source.index('in sorted(\n                due,')
assert "not missing and not background_blocked:" in source and "submit('closing',ident,save_closing_page" in source
from scheduled_live import save_result_detail
from unittest.mock import patch
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    row={'venue':19,'race':1}
    raw={'venue':19,'race':1,'status':'confirmed','fetched_at':now.isoformat(),'tables':[]}
    with patch('scheduled_live.result',return_value=raw) as fetch,patch('scheduled_live.fetch_page') as closing:
        assert save_result_detail(root,now.date(),'19-01',row)==raw
        assert save_result_detail(root,now.date(),'19-01',row)==raw
        fetch.assert_called_once()
        closing.assert_not_called()
    with patch('scheduled_live.result',return_value={**raw,'race':2}):
        try:save_result_detail(root,now.date(),'19-03',{'venue':19,'race':3})
        except ValueError:pass
        else:raise AssertionError('invalid identity accepted')
        assert not (root/'results'/'19-03.json').exists()
print('PASS: final result reservation, independent writes, identity and no duplicate retrieval')

assert not admission_limit('exhibition',('exhibition','d'),[('slot','a'),('result','b'),('reference','c')],False,True,True)
assert admission_limit('schedule',('schedule',),[('slot','a'),('exhibition','b')],False,False,True)
from settlement_worker import score_once
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/now.date().isoformat();root.mkdir()
    with patch('settlement_worker.write_day',side_effect=ValueError('baseline test')),patch('settlement_worker.score_trifecta') as tri,patch('settlement_worker.score_dual') as dual,patch('settlement_worker.audit',return_value={}):
        errors=score_once(root)
        assert 'baseline' in errors
        tri.assert_called_once_with(root);dual.assert_called_once_with(root)
print('PASS: overdue schedule reservation and independent settlement fault isolation')

from fast_live import background_slot_imminent
assert background_slot_imminent(planned-timedelta(seconds=50),[planned])
assert background_slot_imminent(planned,[planned])
assert not background_slot_imminent(planned-timedelta(seconds=56),[planned])
assert not background_slot_imminent(planned+timedelta(seconds=56),[planned])
assert not background_slot_imminent(planned,[])
print('PASS: optional acquisition avoids upcoming timed observation windows')

from live_analysis_worker import analysis_priority,analysis_scan_interval,file_revision
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/'observation.json'
    assert file_revision(f)==0
    f.write_text('{}')
    assert file_revision(f)==f.stat().st_mtime_ns
    f.unlink()
    assert file_revision(f)==0
at=now
assert analysis_scan_interval(at+timedelta(minutes=20),at)==1
assert analysis_scan_interval(at+timedelta(minutes=21),at)==2
assert analysis_scan_interval(at+timedelta(minutes=60),at)==2
assert analysis_scan_interval(at+timedelta(minutes=61),at)==10
older=(at+timedelta(minutes=2),'old',None,None)
urgent=(at+timedelta(minutes=7),'urgent',None,None)
future=(at+timedelta(minutes=20),'future',None,None)
assert sorted([future,older,urgent],key=lambda item:analysis_priority(item,at))==[older,urgent,future]
print('PASS: exact-8 recording prioritized; distant input scans are bounded')

from fast_live import exhibition_retry_delay
assert exhibition_retry_delay(now+timedelta(minutes=19),now)==30
assert exhibition_retry_delay(now+timedelta(minutes=12),now)==20
assert exhibition_retry_delay(now+timedelta(minutes=5),now)==10
from scheduled_live import save_closing_page
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    with patch('scheduled_live.fetch_page',return_value={'status':'saved'}) as fetch:
        for _ in range(2):save_closing_page(root,now.date(),'19-01',{'venue':19,'race':1},'odds3t')
        fetch.assert_called_once()
print('PASS: adaptive exhibition polling and no duplicate closing-page acquisition')

