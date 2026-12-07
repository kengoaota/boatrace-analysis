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

# Recovered entry-only dates and explicit cancelled results are kept separate.
from exhibition14_build import live_identity
from tempfile import TemporaryDirectory
from model.runtime import write_json
with TemporaryDirectory() as td:
    root=Path(td);day='2026-12-06';path=root/day
    write_json(path/'schedule.json',{'races':{'01-01':{'deadline_jst':'10:00','status':'result_posted'},'01-02':{'deadline_jst':'10:30','status':'scheduled'}}})
    write_json(path/'results'/'01-02.json',{'status':'cancelled'})
    write_json(path/'recovery_entries'/'01-01.json',{'status':'saved','source_kind':'official_B_program','archive_boats':{str(i):[4000+i,'A2',5.,5.,35.,35.] for i in range(1,7)}})
    ids,preview,scheduled,settled,cancelled=live_identity(root,day)
    assert set(ids)=={(1,1)} and settled=={(1,1)} and cancelled=={(1,2)} and scheduled==2
print('settlement and recent-history fallback tests PASS')
