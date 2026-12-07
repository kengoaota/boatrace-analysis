import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import JST, KEYS, ORDERS, read, write_json
from model.trifecta import MODES,SOURCE_MODELS, build, save, settle, scored, score_to_file,tick

cut=datetime(2026,12,5,15,0,tzinfo=JST)
at=cut-timedelta(minutes=8)+timedelta(seconds=20)
early=cut-timedelta(minutes=10)
key='05-04'
def page(keys):
    return dict(status='saved', odds={k:12.0 for k in keys}, fetched_at=(at-timedelta(seconds=1)).isoformat(),publisher_at=(cut-timedelta(minutes=8)).isoformat())
rec=dict(slot=8,deadline=cut.isoformat(),planned_at=(cut-timedelta(minutes=8)).isoformat(),publisher_skew_seconds=0,
         pages={'odds3f':page(KEYS),'odds3t':page(['-'.join(map(str,k)) for k in ORDERS])})
rec['pages']['odds3t']['odds'].update({'2-1-4':4.,'6-4-2':5.})
primary=dict(exact8=True,cutoff=cut.isoformat(),calculated_at=at.isoformat(),
             methods={m:dict(model=SOURCE_MODELS[m],combination='1-2-4',probability=.30) for m in MODES[:3]})
quant=dict(key=key,cutoff=cut.isoformat(),model=SOURCE_MODELS['quant_fixed'],quality='prospective_research_only',
           research_only=True,history_through='2026-12-04',calculated_at=early.isoformat(),
           save_attempt_at=early.isoformat(),odds_fetched_at=[early.isoformat()]*2,combination='2-4-6',probability=.24,
           weekly_prediction=dict(model=SOURCE_MODELS['quant_weekly'],status='research_candidate',rule='global:15:1',candidate=dict(combination='1-2-4',probability=.15)))
p=build(key,rec,primary,quant,cut,at)
assert tuple(p['methods'])==MODES
assert [p['methods'][m]['combination'] for m in MODES]==['2-1-4']*3+['6-4-2','2-1-4']
assert abs(p['methods']['new']['probability']-(.30*(1/4)/((1/4)+5/12)))<1e-10
assert all(x['decision']=='hold' for x in p['methods'].values())
assert p['methods']['quant_fixed']['source_slot']==10
assert build(key,rec,primary,quant,cut,cut) is None
assert build(key,rec,primary,{**quant,'save_attempt_at':cut.isoformat()},cut,at)['methods']['quant_fixed']['combination'] is None
assert build(key,rec,primary,{**quant,'history_through':str(cut.date())},cut,at)['methods']['quant_weekly']['combination'] is None
assert build(key,rec,primary,{**quant,'weekly_prediction':{'status':'insufficient_prior_bets'}},cut,at)['methods']['quant_weekly']['combination'] is None
result=dict(status='confirmed', fetched_at=(cut+timedelta(minutes=4)).isoformat(),tables=[
 [['勝式','組番','払戻金','人気'],['3連単','2 - 1 - 4','¥1,320','2'],['','6 - 4 - 2','¥210','3'],
  ['3連複','1 = 2 = 4','¥300','1']],[['返還'],['3']]])
assert settle('2-1-4',result)==(1320,1,0)
assert settle('6-4-2',result)==(210,1,0)
assert settle('1-2-4',result)==(0,0,0)
assert settle('2-1-3',result)==(100,0,1)
assert settle('2-1-4',dict(status='confirmed',tables=[[['3連複','1 = 2 = 4','¥300','1']]])) is None
assert settle('2-1-4',dict(status='cancelled'))==(100,0,1)
with TemporaryDirectory() as tmp:
    r=Path(tmp)/str(cut.date())
    s=save(r,key,rec,primary,{},cut,at)
    assert s['methods']['quant_fixed']['combination'] is None
    s=save(r,key,rec,primary,quant,cut,at+timedelta(seconds=1))
    assert s['methods']['current']['recorded_at']==at.isoformat()
    assert s['methods']['quant_fixed']['recorded_at']!=at.isoformat()
    original=s['methods']['quant_fixed']
    s=save(r,key,rec,primary,{**quant,'combination':'1-2-4'},cut,at+timedelta(seconds=2))
    assert s['methods']['quant_fixed']==original
    write_json(r/'schedule.json',{'races':{key:{'deadline_jst':'15:00','status':'finished'}}})
    assert list(scored(r))==[]
    write_json(r/'results'/f'{key}.json',result)
    assert len(list(scored(r)))==5
    score_to_file(r)
    assert read(r/'trifecta_backtest_day.json')['metrics']['quant_fixed']['roi']==210.0
    report=read(r/'trifecta_backtest_day.json')['coverage']
    assert report['scheduled']==1 and report['results_confirmed']==1
    assert report['by_method']['current']['confirmed_without_scored_prediction']==0
    assert report['by_method']['current']['confirmed_formal_coverage_pct']==100.0
    assert report['formal_matched_pairs']['previous:current']['shared']==1
    assert report['formal_matched_pairs']['previous:current']['metrics']['current']['roi']==1320.0
    class Offline:
        def refresh(self): pass
    tick(r,Offline(),clock=lambda:cut)
    assert read(r/'trifecta_latest.json')['races'][0]['key']==key
print('PASS five methods, order, exact8, quant provenance, no lookahead, immutability, payout/refund scoring')
