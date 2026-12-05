import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.runtime import JST, KEYS, ORDERS, read, write_json
from model.comparison import exact_record
from model.early_comparison import compute, tick, MODES, POLICY, SOURCE_MODELS

cut = datetime(2026,12,5,15,0,tzinfo=JST)
planned = cut-timedelta(minutes=10)
now = planned+timedelta(seconds=25)
key = '05-04'
def page(keys):
    return dict(status='saved',odds={k:12.0 for k in keys},
                fetched_at=(planned+timedelta(seconds=19)).isoformat(),publisher_at=planned.isoformat())
rec = dict(slot=10,deadline=cut.isoformat(),planned_at=planned.isoformat(),publisher_skew_seconds=0,
           pages={'odds3f':page(KEYS),'odds3t':page(['-'.join(map(str,k)) for k in ORDERS])})
rec['pages']['odds3t']['odds']['2-1-4']=4.
primary = dict(calculated_at=now.isoformat(),methods={
    m:dict(model=SOURCE_MODELS[m],combination='1-2-4',probability=.30) for m in MODES[:3]})
q = dict(key=key,cutoff=cut.isoformat(),model=SOURCE_MODELS['quant_fixed'],quality='prospective_research_only',
         research_only=True,history_through='2026-12-04',calculated_at=(planned+timedelta(seconds=20)).isoformat(),
         save_attempt_at=(planned+timedelta(seconds=21)).isoformat(),
         odds_fetched_at=[(planned+timedelta(seconds=19)).isoformat()]*2,combination='1-2-4',probability=.24,
         weekly_prediction=dict(status='insufficient_prior_bets'))
assert exact_record(rec,cut,now,slot=10)
assert not exact_record(rec,cut,now)
assert not exact_record(rec,cut,cut,slot=10)
with TemporaryDirectory() as tmp:
    root=Path(tmp)/str(cut.date())
    with patch('model.early_comparison.build',return_value=primary):
        p=compute(root,key,{'status':'saved'},rec,None,q,cut,now,{})
        assert p['policy']==POLICY and p['slot']==10
        assert tuple(p['methods'])==MODES
        assert all(p['methods'][m]['trifecta']['combination']=='2-1-4' for m in MODES[:4])
        assert p['methods']['quant_weekly']['trifecta']['combination'] is None
        assert 'insufficient_prior_bets' in p['methods']['quant_weekly']['trifecta']['reason']
        assert compute(root,key,{'status':'saved'},rec,None,q,cut,cut,{}) is None
        assert compute(root,key,{'status':'saved'},rec,None,{**q,'history_through':'2026-12-05'},cut,now,{})['methods']['quant_fixed']['status']=='unavailable'
        write_json(root/'schedule.json',{'races':{key:{'deadline_jst':'15:00','status':'scheduled'}}})
        write_json(root/'timed'/key/'1500-10.json',rec)
        write_json(root/'morning_entries'/f'{key}.json',{'status':'saved'})
        class Offline:
            def refresh(self): pass
            def read(self,*args): return q
        with patch('model.early_comparison.history_state',return_value=('20261204',{})):
            tick(root,Offline(),clock=lambda:now)
            saved=read(root/'five_way_10min'/key/'1500.json')
            assert saved['methods']['current']['trifecta']['combination']=='2-1-4'
            assert not (root/'comparison_weather_free').exists()
            assert not (root/'trifecta_reference').exists()
            tick(root,Offline(),clock=lambda:cut)
            assert read(root/'five_way_10min'/key/'1500.json')==saved
            assert len(read(root/'five_way_10min_latest.json')['races'])==1
print('PASS 10-minute isolation, five-way status, odds order, no lookahead, persistence')
