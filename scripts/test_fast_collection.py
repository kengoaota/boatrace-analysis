"""Deterministic concurrent collection test without external network requests."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timedelta
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scheduled_live import collect_slot,read,JST,SLOTS

now=datetime.now(JST)
deadline=now+timedelta(minutes=8)
day=now.date()
row={'venue':19,'race':12}
barrier=Barrier(4,timeout=5)
calls=[]
def fake(day,venue,race,page,deadline,planned):
    calls.append(page)
    barrier.wait()
    return {'page':page,'status':'missing' if page=='odds2tf' else 'saved','publisher_at':now.isoformat()}
with TemporaryDirectory() as d:
    root=Path(d)
    (root/'morning_entries').mkdir()
    (root/'morning_entries'/'19-12.json').write_text('{"status":"saved"}')
    with patch('scheduled_live.fetch_page',side_effect=fake),ThreadPoolExecutor(max_workers=6) as pool:
        collect_slot(root,day,'19-12',row,8,deadline,now,pool)
        path=root/'timed'/'19-12'/f'{deadline:%H%M}-08.json'
        r=read(path,{})
        assert r['status']=='complete' and set(r['pages'])==set(SLOTS[8])
        assert r['publisher_skew_seconds']==0
        assert r['page_status']['odds2tf']=='missing' and 'odds2tf' not in r['required_pages']
        collect_slot(root,day,'19-12',row,8,deadline,now,pool)
        assert len(calls)==4
    with patch('scheduled_live.fetch_page') as fetch:
        collect_slot(root,day,'19-11',row,8,deadline,now-timedelta(seconds=60))
        fetch.assert_not_called()
print('parallel pages, duplicate guard and expired window tests PASS')
