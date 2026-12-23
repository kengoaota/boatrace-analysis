import sys,tempfile
from pathlib import Path
from datetime import datetime,date,timedelta
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from research_shadow import *
now=datetime(2026,12,8,12,0,tzinfo=JST);cut=now+timedelta(minutes=1)
assert admissible(cut,now,now-timedelta(minutes=1),now)
assert not admissible(cut,cut,now,now)
assert not admissible(cut,now,now+timedelta(seconds=1),now)
b={l:(4000+l,'A1',6.,5.,35.,34.) for l in LANES};pr={'boats':[{'boat':l,'exhibition_time':6.7+l*.01} for l in LANES]}
h={str(4000+l):[[date(2026,12,7).toordinal(),l,1,None,.13]] for l in LANES}
F=field(b,3,pr,h,date(2026,12,8).toordinal())
assert F.shape==(6,183) and np.isfinite(F).all()
class Dummy:
    def predict_proba(self,X):return np.full((len(X),2),.5)
q=probabilities([Dummy()]*3,F);assert np.allclose(q,1/120)
assert abs(summarize(q)['trio_probability']-.05)<1e-10
raw={'status':'confirmed','tables':[[['着','枠','ボートレーサー','レースタイム']]+[[str(l),str(l),str(4000+l)+' 選手',''] for l in LANES],[['スタート情報']]+[[str(l)+' .13'] for l in LANES]]}
assert len(parse_results(raw))==6 and parse_results(raw)[1][2]==.13
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'saved.json';put(p,{'a':1},True);put(p,{'a':2},True);assert read(p)=={'a':1}
    try:advance({},date(2026,12,6),Path(d),date(2026,12,8));raise AssertionError('missing history admitted')
    except ValueError:pass
with tempfile.TemporaryDirectory() as d:
    root=Path(d);(root/'timed'/'01-01').mkdir(parents=True)
    (root/'timed'/'01-01'/'1200-09.json').write_text('{"slot":9}')
    assert records(root,'01-01','1200')[3].get('slot')==9
print('shadow cutoff, immutable save, normalization, parsing and missing-history tests OK')
