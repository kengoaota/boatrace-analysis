import sys,copy
from pathlib import Path
from datetime import datetime,timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import JST,KEYS,ORDERS
from model.comparison import exact_record,build
from model.flexible_market import market_pair,select_market
cut=datetime(2026,12,8,15,43,tzinfo=JST); planned=cut-timedelta(minutes=8); now=planned+timedelta(seconds=60)
def page(keys,sec):
    at=planned+timedelta(seconds=sec)
    return dict(status='saved',odds={k:12. for k in keys},fetched_at=at.isoformat(),publisher_at=planned.isoformat(),seconds_to_deadline=(cut-at).total_seconds())
r=dict(slot=8,deadline=cut.isoformat(),planned_at=planned.isoformat(),publisher_skew_seconds=0,pages={'odds3f':page(KEYS,42),'odds3t':page(['-'.join(map(str,k)) for k in ORDERS],59),'beforeinfo':{'status':'saved','fetched_at':(planned+timedelta(seconds=21)).isoformat(),'preview':{'boats':[{'boat':i,'exhibition_time':6.7+i*.01} for i in range(1,7)]}}})
assert not exact_record(r,cut,now)
assert market_pair(r,cut,now)
assert select_market([r],cut,now)==r
assert not market_pair(r,cut,cut)
assert not market_pair(r,cut,planned+timedelta(seconds=58))
bad=copy.deepcopy(r);bad['pages']['odds3t']['odds'].pop('1-2-3')
assert not market_pair(bad,cut,now)
bad=copy.deepcopy(r);bad['pages']['odds3t']['publisher_at']=(cut-timedelta(minutes=21)).isoformat()
assert not market_pair(bad,cut,now)
bad=copy.deepcopy(r);bad['deadline']=(cut+timedelta(minutes=1)).isoformat()
assert not market_pair(bad,cut,now)
early=copy.deepcopy(r);early['slot']=9;early['planned_at']=(cut-timedelta(minutes=9)).isoformat()
assert market_pair(early,cut,now)
from tempfile import TemporaryDirectory
entry={'source_kind':'official_B_program','archive_boats':{str(i):[5000+i,'A1',6,6,35,35] for i in range(1,7)}}
with TemporaryDirectory() as d:
    p=build(Path(d)/'2026-12-08','18-11',entry,r,None,cut,{},now,flexible_market=True)
    assert not p['exact8'] and p['flexible_market']
    assert all(p['methods'][m]['combination'] in KEYS for m in ('current','previous'))
print('PASS: 59-second delayed complete quote accepted; exact8 untouched; invalid, future and stale observations rejected')
