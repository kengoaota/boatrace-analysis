"""Regression test for strict timetable identity, source precedence and past provenance."""
import sys,tempfile
from pathlib import Path
from datetime import datetime,date
from bs4 import BeautifulSoup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from race_timetable import parse_timetable,enrich,merge_missing
from collect_live import JST,write_json
from scheduled_live import read
day=date(2026,12,3); now=datetime(2026,12,4,0,30,tzinfo=JST)
def page(v=21,d='20261203'):
    header=''.join(f'<th><a href="/owpc/pc/race/racelist?hd={d}&amp;jcd={v:02}&amp;rno={i}">{i}R</a></th>' for i in range(1,13))
    times=''.join(f'<td>{8+i//2:02}:{(i%2)*30:02}</td>' for i in range(1,13))
    return BeautifulSoup(f'<div class="contentsFrame1"><table><tr><th>レース</th>{header}</tr><tr><th>締切予定時刻</th>{times}</tr></table></div>','html.parser')
assert len(parse_timetable(page(),day,21))==12
for bad in (page(v=22),page(d='20261202')):
    try:parse_timetable(bad,day,21)
    except ValueError:pass
    else:raise AssertionError('wrong identity accepted')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/str(day)
    write_json(root/'venue_timetables/21.json',{'date':str(day),'venue':21,'times':{'1':'08:47','2':'09:13'},'observed_at':now.isoformat(),'source':'official test'})
    old={'21-01':{'venue':21,'race':1,'status':'result_posted','deadline_jst':None},'21-02':{'venue':21,'race':2,'status':'result_posted','deadline_jst':'09:14'}}
    write_json(root/'schedule.json',{'date':str(day),'races':old})
    new=merge_missing(root,day,old,read,now)
    assert new['21-01']['deadline_jst']=='08:47' and new['21-01']['deadline_status']=='official_timetable_retrospective'
    assert new['21-02']==old['21-02']
    assert enrich(root,day,'21-01',{'deadline_jst':'08:48'},new['21-01'],{},now,read)['deadline_jst']=='08:48'
    assert enrich(root,day,'21-01',{},new['21-01'],{},now,read)['deadline_jst']=='08:47'
    assert not (root/'timed').exists()
print('cutoff identity, source precedence and retrospective provenance PASS')
