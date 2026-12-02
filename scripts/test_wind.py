import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from math import pi
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.wind import calibrate,model_weather
rows=[{'code':c,'direction':((c-1+6)%16)//2,'day':f'2026-11-{10+i:02}'} for i,c in enumerate((1,3,7,9,14,16))]
m=calibrate(rows)
assert m['offset_candidates']==[6] and len(m['mapping'])==16
bad=rows+[{'code':1,'direction':6,'day':'2026-11-30'}]
assert not calibrate(bad)['offset_candidates']
with TemporaryDirectory() as d:
    root=Path(d)/'2026-12-02'
    p={'weather_source_label':'水面気象情報　11R時点','weather':{'wind_m_s':1,'wave_cm':1,'wind_direction_css':'is-wind5'}}
    assert model_weather(root,19,12,p)[0] is None
    (root.parent/'wind_calibration.json').write_text(json.dumps({'schema':'wind-archive-pairs-v1','archive_through':'2026-12-01','venues':{'19':m}}))
    assert model_weather(root,19,12,p)[0]==(1,1,5*pi/4)
    assert model_weather(root,19,11,p)[0] is None
print('wind conversion and fail-closed tests PASS')

from model.wind import reference_weather
from model.runtime import features
import numpy as np
with TemporaryDirectory() as d:
    root=Path(d)/'2026-12-02'
    p={'weather_source_label':'水面気象情報　11R時点','weather':{'wind_m_s':6,'wave_cm':3,'wind_direction_css':'is-wind5'}}
    weather,status,ref=reference_weather(root,19,12,p)
    assert weather==(6,3,None) and ref['role']=='reference_only'
    (root.parent/'wind_calibration.json').write_text('{broken')
    assert reference_weather(root,19,12,p)[0]==weather
    (root.parent/'wind_calibration.json').write_text(json.dumps({'schema':'wind-archive-pairs-v1','archive_through':'2026-12-01','venues':{'19':m}}))
    assert reference_weather(root,19,12,p)[0]==weather
    assert reference_weather(root,19,11,p)[0] is None
    p['weather'].pop('wave_cm')
    assert reference_weather(root,19,12,p)[0] is None
    boats={i:(5000+i,'A1',6,6,35,35) for i in range(1,7)}
    preview={'boats':[{'boat':i,'exhibition_time':6.7+i*.01} for i in range(1,7)]}
    _,_,full=features(boats,19,{},preview,weather)
    assert np.all(full[:,-2:]==0)
    assert np.allclose(full[:,-4],np.linspace(-1,1,6)*6/5)
    assert np.allclose(full[:,-3],np.linspace(-1,1,6)*3/5)
print('reference-only wind direction tests PASS')
