"""No network or live publication: missing suffix, weekly reference separation."""
from datetime import date,timedelta
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v3.0-github-sidecar-20261205'))
import shadow_live as s
import weekly
day=date(2026,12,6)
with TemporaryDirectory() as tmp:
    raw=Path(tmp)
    try:s.history_limit(raw,day);raise AssertionError('unbounded stale accepted')
    except ValueError:pass
    for k in 'BK':(raw/(k+'261204.lzh')).touch()
    assert s.history_limit(raw,day)==day-timedelta(days=1)
    for k in 'BK':(raw/(k+'261205.lzh')).touch()
    assert s.history_limit(raw,day)==day
rule=weekly.rule_key('global',15,.9)
plan={'week_start':'2026-12-01','venues':{'1':{'rule':None,'reference_rule':rule,'prior_score':80,'prior_bets':25,'status':'score_below_100'}}}
candidate={'combination':'1-2-3','probability':.2}
r=weekly.attach({}, {rule:None},plan,1,{rule:candidate})
assert r['weekly_prediction']['candidate'] is None
assert r['weekly_prediction']['reference_candidate']==candidate
assert r['weekly_prediction']['reference_only']
print('PASS: bounded stale suffix; weekly reference not promoted')
