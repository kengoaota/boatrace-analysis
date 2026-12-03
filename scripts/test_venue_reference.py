"""Offline regression: fixed learned venue pick and odds-linked EV without future data."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timedelta
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import read,KEYS,write_json
from model.venue_reference import save_reference,summary,ev_candidate,evaluate_candidate,calibrated_probabilities,prior_validation,MODEL,CAL_POLICY,CAL_ALPHA,CAL_PAYOUT
from collect_live import JST

with TemporaryDirectory() as tmp:
    root=Path(tmp)/'2026-12-03'
    cutoff=datetime(2026,12,3,11,12,tzinfo=JST)
    am=datetime(2026,12,3,6,30,tzinfo=JST)
    entry={'fetched_at':am.isoformat(),'status':'saved'}
    probs=np.full(20,.7/19);probs[3]=.3
    boats={i:None for i in range(1,7)}
    with patch('model.runtime.assets',return_value=({'late_base_2':object()},None,None,None)),patch('model.runtime.boat_data',return_value=boats),patch('model.runtime.features',return_value=(None,None,None)),patch('model.runtime.probabilities',return_value=probs):
        save_reference(root,'02-02',entry,[],cutoff,{},'20261202',am,'morning')
        base=read(root/'venue_fixed'/'02-02'/'base.json')
        assert base['forecast_kind']=='morning' and base['weight_key']=='late_base_2'
        assert base['combination']==KEYS[3]
        planned=cutoff-timedelta(minutes=15)
        odds=dict.fromkeys(KEYS,4.0)
        page={'status':'saved','odds':odds,'fetched_at':(planned+timedelta(seconds=5)).isoformat(),'publisher_at':planned.isoformat()}
        rec={'slot':15,'deadline':cutoff.isoformat(),'planned_at':planned.isoformat(),'pages':{'odds3f':page}}
        save_reference(root,'02-02',entry,[rec],cutoff,{},'20261202',planned+timedelta(seconds=10),'morning')
        out=root/'venue_fixed'/'02-02'/'1112-15.json'
        q=read(out)
        assert abs(q['expected_return']-1.2)<1e-12 and q['decision']=='hold'
        ev=read(root/'venue_fixed'/'02-02'/'1112-15-ev.json')
        assert ev['candidate']['combination']==KEYS[3] and ev['evaluated_combinations']==20
        assert ev['shadow_eligible'] and ev['decision']=='hold' and not ev['validated']
        cal=read(root/'venue_fixed'/'02-02'/'1112-15-cal-ev.json')
        assert cal['policy']==CAL_POLICY and not cal['validated']
        assert cal['candidate']['combination']==KEYS[3]
        assert abs(cal['candidate']['probability']-(CAL_ALPHA*.3+(1-CAL_ALPHA)/20))<1e-12
        assert abs(cal['candidate']['expected_return']-cal['candidate']['probability']*4*CAL_PAYOUT)<1e-12
        assert cal['same_policy_monthly_roi'] is None and cal['venue_trend']=='insufficient'
        assert abs(sum(calibrated_probabilities(base['probabilities'],odds).values())-1)<1e-12
        p=dict.fromkeys(KEYS,.025);p[KEYS[0]]=.30;p[KEYS[1]]=.25
        o=dict.fromkeys(KEYS,3.);o[KEYS[1]]=5.
        candidate,maximum=ev_candidate(p,o)
        assert candidate['combination']==KEYS[1] and maximum==candidate
        assert evaluate_candidate(candidate,8)[0]=='hold'
        assert evaluate_candidate({'expected_return':.9},8)[0]=='skip'
        assert read(root/'venue_fixed'/'02-02'/'base.json')==base
        page['odds'][KEYS[3]]=100
        save_reference(root,'02-02',entry,[rec],cutoff,{},'20261202',planned+timedelta(seconds=20),'morning')
        assert read(out)==q
        save_reference(root,'02-03',entry,[],cutoff,{},'20261203',am,'morning')
        assert not (root/'venue_fixed'/'02-03'/'base.json').exists()
        summary(root,{'02-02':{'deadline_jst':'11:12'},'02-03':{'deadline_jst':'11:39'}},read)
        j=read(root/'venue_fixed_latest.json')
        assert len(j['races'])==2 and j['races'][0]['latest']==q and j['races'][1]['base'] is None
        assert j['races'][0]['ev_latest']==ev and j['races'][0]['calibrated_ev_latest']==cal
with TemporaryDirectory() as tmp:
    parent=Path(tmp)
    def daily(day,bets,paid):
        write_json(parent/day/'backtest_day.json',{'date':day,'venue_ev_shadow_metrics':{
            f'{MODEL}/{CAL_POLICY}/8/2':{'bets':bets,'stake':bets*100,'return':paid,'hits':10},
            f'{MODEL}/{CAL_POLICY}/15/2':{'bets':100,'stake':10000,'return':90000,'hits':100},
            f'{MODEL}/other/8/2':{'bets':100,'stake':10000,'return':90000,'hits':100}}})
    daily('2026-11-10',60,6000)
    daily('2026-11-25',60,6600)
    daily('2026-12-03',100,99999)
    stats=prior_validation(str(parent),'2026-12-03',CAL_POLICY)['2']
    assert stats['previous_month']['bets']==120 and stats['previous_month']['roi']==1.05
    assert stats['trend']=='rising' and stats['review_ready']
    assert prior_validation(str(parent),'2026-12-03',CAL_POLICY)['3']['trend']=='insufficient'
print('venue morning, calibrated EV and prior-only validation tests PASS')
