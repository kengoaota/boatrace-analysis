"""Offline checks for the independent venue research layer."""
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.venue_research import Research, NAMES, applicable, methods, publish, replay, update_aligned, aligned_summary, POLICY, KEYS

from scheduled_live import read  # Exercise actual production reader, not a permissive test substitute.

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
    # Isolate the selected-method path from retrospective fallback statistics.
    chosen={'selected':'B前','methods':{'B前':{'roi':120,'trend':'rising','settled':50,'venue_gate':True}},
            'evaluation_month':'2026-11','venue_gate':True}
    write(root/'morning_entries'/'02-01.json',{'status':'saved','fetched_at':now.isoformat()})
    write(root/'morning_entries'/'02-07.json',{'status':'saved','fetched_at':now.isoformat()})
    with patch('model.venue_research.replay',return_value=(state,None)), patch('model.venue_research.methods',return_value=chosen), patch('model.venue_research.calibrated',return_value={'B':{'validated':True,'rates':[.2]*8}}):
        publish(root,races,'fixture',read,write,lambda x:boats,now)
        plan=read(root/'research_venue_plan_v2.json')
        rows=read(root/'research_venue_latest_v2.json')['races']
        assert plan['verified_replay'] and plan['venues']['2']['selected']=='B前'
        base=rows[0]
        assert base['selected']=='B前' and base['combination']==base['candidates']['B前']
        assert base['raw_probability']==base['candidate_probabilities']['B前']
        assert base['probability']==.2 and base['calibration_policy']=='prior-bin-v1'
        assert read(root/'research_venue_only'/'02-01'/'1045.json')['shadow_eligible']
        assert rows[1]['combination'] is None and base['all_methods']
        assert all(x['decision']=='hold' and x['quality']=='reference' for x in rows)
        publish(root,races,'fixture',read,write,lambda x:boats,now+timedelta(hours=1))
        assert read(root/'research_venue_plan_v2.json')==plan
        assert read(root/'research_venue_latest_v2.json')['races']==rows
    cutoff=datetime.fromisoformat(base['cutoff'])
    planned=cutoff-timedelta(minutes=8)
    # Use a controlled eligible ticket without re-ranking by the odds.
    base={**base,'probability':.2}
    odds={k:10. for k in KEYS}; odds[base['combination']]=6.
    record={'slot':8,'deadline':cutoff.isoformat(),'planned_at':planned.isoformat(),
            'pages':{'odds3f':{'status':'saved','fetched_at':(planned+timedelta(seconds=10)).isoformat(),
                              'publisher_at':planned.isoformat(),'odds':odds}}}
    update_aligned(root,base['key'],base,[record],cutoff,planned+timedelta(seconds=20),read,write)
    result=read(root/'research_selected'/base['key']/'1045-08.json')
    assert result['selected']=='B前' and result['combination']==base['combination']
    assert abs(result['expected_return']-1.2)<1e-10
    assert result['shadow_eligible'] and result['decision']=='hold' and not result['validated']
    assert aligned_summary(root,base['key'],base,'1045',read)['latest']==result
    # A late calculation or revised deadline must not create a forecast.
    update_aligned(root,'late',base,[record],cutoff,cutoff,read,write)
    assert not (root/'research_selected'/'late').exists()
from model.venue_research import monthly_comparison
mstate=Research()
mstate.ledger=[
    (date(2026,10,1),2,1,True,0,100,[0]*9),
    (date(2026,11,1),2,1,True,0,120,[0]*9),
    (date(2026,12,1),2,1,True,0,150,[0]*9),
    (date(2026,12,2),2,7,True,0,900,[0]*9),
    (date(2026,12,3),2,1,True,0,900,[0]*9),
    (date(2026,12,2),3,1,True,0,900,[0]*9)]
m=monthly_comparison(mstate,2,'123前',day)
assert [v['roi'] for v in m['months'].values()]==[100,120,150]
assert m['delta_pp']==30 and m['trend']=='rising' and m['provisional']
assert m['months']['2026-12']['settled']==1 and m['through']=='2026-12-02'
assert monthly_comparison(None,2,'123前',day)['trend']=='insufficient'
print('venue research offline tests PASS')

# The repaired prefix is explicitly stale; never claim the missing date as learned.
from model.venue_research import _replay_complete
with TemporaryDirectory() as tmp:
    p=Path(tmp)
    for k in 'BK':(p/(k+'261201.lzh')).touch()
    state=Research();state.training_through='2026-12-01'
    with patch('model.venue_research._replay_complete',return_value=(state,None)):
        stale,err=replay(tmp,day)
        assert stale is state and 'reference history through 2026-12-01' in err
        assert monthly_comparison(stale,2,'C全',day)['through']=='2026-12-01'
        root=p/day.isoformat()
        write(root/'morning_entries'/'02-01.json',{'status':'saved','fetched_at':now.isoformat()})
        chosen={'selected':'B前','methods':{'B前':{'roi':120,'trend':'rising','settled':50,'venue_gate':True}},'evaluation_month':'2026-11','venue_gate':True}
        with patch('model.venue_research.replay',return_value=(state,err)),patch('model.venue_research.methods',return_value=chosen),patch('model.venue_research.calibrated',return_value={}):
            publish(root,{'02-01':{'status':'scheduled','deadline_jst':'10:45'}},tmp,read,write,lambda x:boats,now)
            row=read(root/'research_venue_latest_v2.json')['races'][0]
            assert row['combination'] and row['probability'] and not row['venue_gate']
            assert row['history_status']=='stale_reference' and row['probability_kind']=='unvalidated_raw_reference'
            assert not read(root/'research_venue_plan_v2.json')['verified_replay']
print('archive-continuity regression PASS')
