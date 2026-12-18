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
deadline=now+timedelta(minutes=20)
day=now.date()
row={'venue':19,'race':12}
barrier=Barrier(len(SLOTS[20]),timeout=5)
calls=[]
def fake(day,venue,race,page,deadline,planned):
    calls.append(page)
    barrier.wait()
    return {'page':page,'status':'saved','publisher_at':now.isoformat()}
with TemporaryDirectory() as d:
    root=Path(d)
    (root/'morning_entries').mkdir()
    (root/'morning_entries'/'19-12.json').write_text('{"status":"saved"}')
    with patch('scheduled_live.fetch_page',side_effect=fake),ThreadPoolExecutor(max_workers=6) as pool:
        collect_slot(root,day,'19-12',row,20,deadline,now,pool)
        path=root/'timed'/'19-12'/f'{deadline:%H%M}-20.json'
        r=read(path,{})
        assert r['status']=='complete' and set(r['pages'])==set(SLOTS[20])
        assert set(r['required_pages'])==set(SLOTS[20])
        assert all(v=='saved' for v in r['page_status'].values())
        collect_slot(root,day,'19-12',row,20,deadline,now,pool)
        assert len(calls)==len(SLOTS[20])
    slot8_deadline=now+timedelta(minutes=8)
    with patch('scheduled_live.fetch_page',return_value={'page':'beforeinfo','status':'saved'}) as fetch:
        collect_slot(root,day,'19-12',row,8,slot8_deadline,now)
        assert fetch.call_count==1 and fetch.call_args.args[3]=='beforeinfo'
        collect_slot(root,day,'19-12',row,8,slot8_deadline,now)
        assert fetch.call_count==1
    with patch('scheduled_live.fetch_page') as fetch:
        collect_slot(root,day,'19-11',row,8,deadline,now-timedelta(seconds=60))
        fetch.assert_not_called()
print('parallel pages, duplicate guard and expired window tests PASS')
