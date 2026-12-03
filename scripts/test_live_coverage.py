"""Regression: all races counted; saved late or incomplete quotes are not complete."""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import audit, JST, write_json

now=datetime(2026,12,3,12,0,tzinfo=JST)
with TemporaryDirectory() as tmp:
    root=Path(tmp)/'2026-12-03'
    races={
        '02-01':{'deadline_jst':'10:00','status':'result_posted'},
        '02-02':{'deadline_jst':None,'status':'result_posted'},
        '02-03':{'deadline_jst':'11:00','status':'result_posted'},
        '02-04':{'deadline_jst':'11:30','status':'result_posted'},
        '02-05':{'deadline_jst':'13:00','status':'scheduled'}}
    def record(key,cutoff,offset,missing=False):
        d=datetime.fromisoformat(f'2026-12-03T{cutoff}:00+09:00')
        fetched=(d-timedelta(minutes=8)+timedelta(seconds=offset)).isoformat()
        pages={}
        for p,n in [('odds3f',20),('odds3t',120),('odds2tf',15),('beforeinfo',0)]:
            pages[p]={'status':'saved','fetched_at':fetched,
                      'odds':{str(i):2.0 for i in range(n)}}
        pages['odds2tf']['odds']['0']=None
        if missing: pages['odds3t']['odds']['0']=None
        write_json(root/'timed'/key/f'{d:%H%M}-08.json',{'status':'complete','pages':pages})
    record('02-01','10:00',15)
    record('02-03','11:00',70)
    record('02-04','11:30',15,True)
    with patch('model.runtime.datetime', wraps=datetime) as clock:
        clock.now.return_value=now
        a=audit(root,races,{})
    assert a['race_count']==5
    assert all(sum(v.values())==5 for v in a['slots'].values())
    assert a['slots']['8']=={'complete':1,'deadline_unknown':1,'incomplete_or_late':2,'pending':1},a
    assert '10' not in a['slots']
    assert a['coverage']['8']['odds_complete']==1
    assert a['coverage']['8']['by_page']['odds3f']['on_time']==2
    assert a['coverage']['8']['by_page']['odds2tf']['on_time']==0
    assert a['coverage']['8']['elapsed_without_complete']==2
    assert a['coverage']['8']['unknown_cutoff']==1
print('live coverage audit tests PASS')
