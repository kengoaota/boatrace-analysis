import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timedelta
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.comparison import build,exact_record,month_labels,ticket,save
from model.runtime import JST,KEYS,ORDERS,read
now=datetime(2026,12,4,15,41,30,tzinfo=JST);cutoff=now.replace(minute=49,second=0)
planned=cutoff-timedelta(minutes=8)
assert month_labels(now.date())==['2026-09','2026-10','2026-11','2026-12']
entry={'source_kind':'official_B_program','archive_boats':{str(i):[5000+i,'A1',6,6,35,35] for i in range(1,7)}}
def page(keys):
    return {'status':'saved','odds':{k:8.0 for k in keys},'fetched_at':now.isoformat(),'publisher_at':planned.isoformat(),'seconds_to_deadline':450}
rec={'slot':8,'deadline':cutoff.isoformat(),'planned_at':planned.isoformat(),'publisher_skew_seconds':0,'pages':{'odds3f':page(KEYS),'odds3t':page(['-'.join(map(str,k)) for k in ORDERS]),'beforeinfo':{'status':'saved','fetched_at':now.isoformat(),'preview':{'boats':[{'boat':i,'exhibition_time':6.7+i*.01} for i in range(1,7)]}}}}
assert exact_record(rec,cutoff,now)
assert not exact_record(rec,cutoff,cutoff)
with TemporaryDirectory() as d:
    root=Path(d)/'2026-12-04'
    with patch('model.runtime.reference_weather',side_effect=AssertionError('weather must not be read')):
        p=build(root,'05-12',entry,rec,None,cutoff,{},now)
        assert p['weather_used'] is False and p['exact8']
        for m in ('current','previous'):
            t=p['methods'][m]
            assert t['combination'] in KEYS and t['expected_return']>0 and t['decision']=='hold'
            assert all(v['roi'] is None for v in t['monthly']['months'].values())
        save(root,'05-12',entry,rec,None,cutoff,{},now)
        f=root/'comparison_weather_free'/'05-12'/'1549.json'
        old=read(f)
        save(root,'05-12',entry,{},None,cutoff,{},now+timedelta(seconds=5))
        assert read(f)==old
print('PASS: no weather read, no-rule venue candidate, exact8, three-way separate reference, four-month unknowns preserved')

# Exhibition timestamps need not match the exact odds capture window.
from model.preview_policy import select_preview
import copy
older=copy.deepcopy(rec);older['slot']=20
older['pages']['beforeinfo']['fetched_at']=(cutoff-timedelta(minutes=20)).isoformat()
no8=copy.deepcopy(rec);del no8['pages']['beforeinfo']
future=copy.deepcopy(rec);future['pages']['beforeinfo']['fetched_at']=(now+timedelta(seconds=1)).isoformat()
assert select_preview([future,older],cutoff,now)==older['pages']['beforeinfo']
assert select_preview([older,rec],cutoff,now)==rec['pages']['beforeinfo']
assert select_preview([future],cutoff,now) is None
assert select_preview([rec],cutoff,cutoff) is None
wrong=copy.deepcopy(older);wrong['deadline']=(cutoff+timedelta(minutes=1)).isoformat()
assert select_preview([wrong],cutoff,now) is None
with TemporaryDirectory() as d:
    root=Path(d)/'2026-12-04'
    result=build(root,'05-12',entry,no8,None,cutoff,{},now,preview_records=[older])
    assert result['exact8'] and result['exhibition_fetched_at']==older['pages']['beforeinfo']['fetched_at']
    assert 'B' in result['expert_probabilities']
print('PASS: earlier complete exhibition accepted independently of exact odds; future/cutoff mismatches excluded')

# Real slot-8 prices remain eligible for a later pre-cutoff reference;
# the original formal timing check remains unchanged.
late=planned+timedelta(seconds=95)
assert not exact_record(rec,cutoff,late)
assert exact_record(rec,cutoff,late,allow_late_calculation=True)
with TemporaryDirectory() as d:
    root=Path(d)/'2026-12-04'
    p=build(root,'05-12',entry,rec,None,cutoff,{},late)
    assert p['exact8'] and all(p['methods'][m]['combination'] for m in ('current','previous'))
    save(root,'05-12',entry,rec,None,cutoff,{},late,clock=lambda:cutoff)
    assert not (root/'comparison_weather_free'/'05-12'/'1549.json').exists()
    save(root,'05-12',entry,rec,None,cutoff,{},late,clock=lambda:late+timedelta(seconds=1))
    p=read(root/'comparison_weather_free'/'05-12'/'1549.json')
    assert p['calculated_at']==(late+timedelta(seconds=1)).isoformat()
print('PASS: late pre-cutoff reference, real completion time, no after-cutoff save')
