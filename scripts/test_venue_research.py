"""Offline checks for the independent venue research layer."""
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.venue_research import Research, NAMES, applicable, methods, publish, replay

def read(p, default=None):
    return json.loads(p.read_text()) if p.is_file() else default

def write(p, payload):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(payload,ensure_ascii=False))

day=date(2026,12,3)
now=datetime(2026,12,3,6,30,tzinfo=timezone(timedelta(hours=9)))
boats={i:(4000+i,'A1',6.0,5.5,35.0,35.0) for i in range(1,7)}
assert len(NAMES)==9 and applicable('123前',6) and not applicable('123前',7)
state=Research()
forecast=state.predict([(2,1,boats)],day)
assert forecast[-1].shape==(1,9) and forecast[-1][0,0]==0
assert len(methods(state,2,day)['methods'])==27
assert methods(state,2,day)['selected'] is None
for i in range(25):
    state.ledger.append((date(2026,11,1),2,1,True,0,200,[0]*9))
# Today's results must not influence the prior-month choice.
state.ledger.append((day,2,1,True,1,9000,[1]*9))
assert methods(state,2,day)['methods']['123全']['roi']==200
with TemporaryDirectory() as tmp:
    root=Path(tmp)/day.isoformat()
    assert replay(str(Path(tmp)/'missing'),day)[0] is None
    races={'02-01':{'status':'scheduled','deadline_jst':'10:45'},
           '02-07':{'status':'scheduled','deadline_jst':'13:30'}}
    publish(root,races,None,read,write,lambda x:boats,now)
    plan=read(root/'research_venue_plan.json')
    assert plan['venues']['2']['selected']=='123前'
    rows=read(root/'research_venue_latest.json')['races']
    assert rows[0]['combination']=='1-2-3' and rows[1]['combination'] is None
    assert all(x['decision']=='hold' and x['quality']=='reference' for x in rows)
    publish(root,races,None,read,write,lambda x:boats,now+timedelta(hours=1))
    assert read(root/'research_venue_plan.json')==plan
    assert read(root/'research_venue_latest.json')['races']==rows
    write(root/'morning_entries'/'02-01.json',{'status':'saved'})
    with patch('model.venue_research.replay',return_value=(state,None)):
        publish(root,races,'fixture',read,write,lambda x:boats,now+timedelta(hours=2))
    updated=read(root/'research_venue_latest.json')['races'][0]
    assert updated['all_methods'] and len(updated['candidates'])==18
    assert updated['decision']=='hold' and read(root/'research_venue_plan.json')==plan
print('venue research offline tests PASS')
