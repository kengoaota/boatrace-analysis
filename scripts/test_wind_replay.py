"""Replay only the saved pre-deadline snapshot; never load its outcome."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import make_prediction, read, history_state
from copy import deepcopy

snapshot=read(Path(sys.argv[1]))
cutoff=datetime.fromisoformat(snapshot['deadline'])
now=datetime.fromisoformat('2026-12-02T22:37:44+09:00')
assert cutoff>now
assert snapshot['slot']==8
assert all(datetime.fromisoformat(p['fetched_at'])<=now for p in snapshot['pages'].values())
through,history=history_state(None)
assert through<'20261202'
with TemporaryDirectory() as tmp:
    root=Path(tmp)/'2026-12-02'
    forecasts=[]
    for direction in (None,'is-wind5','is-wind12'):
        s=deepcopy(snapshot)
        s['pages']['beforeinfo']['preview']['weather']['wind_direction_css']=direction
        p=make_prediction(root,'19-12',s['pages']['racelist'],[s],cutoff,history,now)
        assert p['quality']=='formal'
        assert p['display']['decision'] in ('buy','skip')
        assert p['weather_input_status']=='direction_reference_only'
        forecasts.append(p)
    for p in forecasts[1:]:
        assert np.allclose(p['probabilities']['fixed'],forecasts[0]['probabilities']['fixed'])
        assert p['display']==forecasts[0]['display']
    print('saved snapshot replay PASS:', forecasts[0]['display'])
