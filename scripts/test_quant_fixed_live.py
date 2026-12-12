import sys
from datetime import datetime,timedelta
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quant_fixed_live import pair,JST
c=datetime(2026,12,8,15,0,tzinfo=JST);now=c-timedelta(minutes=6)
ks={'odds3f':{'1-2-3'},'odds3t':{'1-2-3'}}
def rec(minutes):
    t=c-timedelta(minutes=minutes)
    return {'deadline':c.isoformat(),'slot':15,'pages':{k:{'publisher_at':t.isoformat(),'fetched_at':(t+timedelta(seconds=10)).isoformat(),'status':'saved','odds':{'1-2-3':3.0}} for k in ks}}
assert pair(rec(15),c,now,ks)
assert pair(rec(8),c,now,ks)
assert not pair(rec(21),c,now,ks)
assert not pair(rec(5),c,now,ks)
assert not pair(rec(8),c,c,ks)
r=rec(8);r['pages']['odds3f']['odds']={};assert not pair(r,c,now,ks)
r=rec(8);r['pages']['odds3f']['publisher_at']=(c-timedelta(minutes=15)).isoformat();assert not pair(r,c,now,ks)
print('quant flexible input timing tests passed')

from quant_history_quality import classify,PARTIAL,REASON
assert classify([['2026-12-08','10-01',REASON]])==PARTIAL
