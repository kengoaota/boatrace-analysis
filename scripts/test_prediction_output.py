"""Verify explicit holds, immutable formal files, and skip candidate semantics."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import choose, read, write_hold, write_json, JST
from unittest.mock import patch
from model.runtime import publish_day

now=datetime(2026,12,3,12,0,tzinfo=JST)
cutoff=now+timedelta(minutes=7)
with TemporaryDirectory() as directory:
    root=Path(directory)/now.date().isoformat()
    revision=cutoff.strftime('%H%M')
    output=root/'prediction_timed'/'19-12'
    write_json(root/'schedule.json',{'races':{'19-12':{'venue':19,'race':12,'status':'scheduled','deadline_jst':cutoff.strftime('%H:%M')}}})
    with patch('model.runtime.history_state',return_value=('20261130',{})), patch('model.runtime.datetime',wraps=datetime) as clock:
        clock.now.return_value=now
        publish_day(root,only_key='19-12')
        assert read(output/f'reference-{revision}.json')['display']['decision']=='hold'
        publish_day(root)
        assert read(root/'predictions_latest.json')['races'][0]['prediction']['display']['decision']=='hold'
    formal=output/f'formal-{revision}.json'
    write_json(formal,{'quality':'formal'})
    write_hold(output,'19-12',cutoff,now,'must not replace')
    assert read(formal)=={'quality':'formal'}
p=np.full(20,.05);p[0]=.10
odds=np.full(20,5.);ratio=np.ones(20)
skip=choose(p,odds,ratio,{'cap':20,'cutoff':1.0})
assert skip['decision']=='skip' and skip['combination']=='1-2-3' and skip['expected_return']==.5 and not skip.get('stake_yen')
odds[0]=12.
buy=choose(p,odds,ratio,{'cap':20,'cutoff':1.0})
assert buy['decision']=='buy' and buy['stake_yen']==100
print('prediction output tests PASS')

# The entry-only reference is timestamped and never promotes recovery to morning.
from model.runtime import entry_only_reference
entry={'status':'saved','source_kind':'official_B_program','fetched_at':'2026-12-07T07:00:00+09:00',
       'archive_boats':{str(i):[4000+i,'A2',5.0,5.0,35.0,35.0] for i in range(1,7)}}
cut=datetime(2026,12,7,12,0,tzinfo=JST)
am=datetime(2026,12,7,7,30,tzinfo=JST)
late=datetime(2026,12,7,9,0,tzinfo=JST)
# Match the production entry feature schema, rather than a stale hard-coded width.
from model.runtime import features, boat_data
width=features(boat_data(entry),19,{})[0].shape[1]
assert width==19
w={'late_base_global':np.zeros((3,width)),'late_base_19':np.zeros((3,width))}
with patch('model.runtime.assets',return_value=(w,{}, {},{})):
    a=entry_only_reference(entry,'19-01',cut,{},'20261205',am,'morning')
    assert a['phase']=='morning_observed' and a['odds_used'] is False and a['research_only'] is True
    assert a['history_status']=='stale_reference'
    assert np.isclose(a['trio']['probability'],1/20)
    assert np.isclose(a['trifecta']['probability'],1/120)
    assert set(a['trio']['combination'].split('-'))==set(a['trifecta']['combination'].split('-'))
    assert entry_only_reference(entry,'19-01',cut,{},'20261205',late,'morning')['phase']=='intraday_reference'
    assert entry_only_reference(entry,'19-01',cut,{},'20261205',late,'recovery')['phase']=='intraday_reference'
    assert entry_only_reference(entry,'19-01',cut,{},'20261207',am,'morning') is None
    assert entry_only_reference(entry,'19-01',cut,{},'20261205',cut,'recovery') is None
    assert entry_only_reference(dict(entry,fetched_at='2026-12-07T10:00:00+09:00'),'19-01',cut,{},'20261205',late,'recovery') is None
print('entry-only reference timestamps and native probabilities PASS')
