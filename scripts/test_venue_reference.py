"""Offline regression: fixed learned venue pick and odds-linked EV without future data."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timedelta
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import read,KEYS
from model.venue_reference import save_reference,summary,ev_candidate,evaluate_candidate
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
        assert j['races'][0]['ev_latest']==ev
print('venue morning and observed EV tests PASS')
