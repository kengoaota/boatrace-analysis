import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exhibition14_recovery import time_only,index_day,official_times
ids={l:4000+l for l in range(1,7)}
d='2026-11-28';v=1;r=1
race={'date':d,'stadium_number':v,'race_number':r,'racers':{str(l):{'entry_number':l,'number':ids[l]} for l in ids},'preview':{'date':d,'stadium_number':v,'race_number':r,'racers':{str(l):{'entry_number':l,'exhibition_time':6.8,'course_number':None,'start_timing':None} for l in ids}}}
assert len(time_only(d,v,r,race,ids))==6
assert index_day({'programs':{'stadiums':{'01':{'races':{'01':race}}}}})[(1,1)] is race
try:time_only(d,v,r,race,{**ids,1:9999})
except ValueError:pass
else:raise AssertionError('identity mismatch allowed')
html='<table>'+''.join(f'<tr><td>{l}</td><td></td><td><a href="/racer?toban={ids[l]}">name</a></td><td>52</td><td>6.80</td><td>0</td></tr>' for l in ids)+'</table>'
assert len(official_times(html,ids))==6
try:official_times(html,{**ids,1:9999})
except ValueError:pass
else:raise AssertionError('official identity mismatch allowed')
print('historical exhibition time recovery tests PASS')
