from datetime import datetime,timedelta
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from quant_weekly_recovery import result,plan,capture,read,POLICY,display
from quant_fixed_live import JST
c=datetime(2026,12,8,15,0,tzinfo=JST);n=c-timedelta(minutes=10)
raw={'status':'confirmed','fetched_at':(c+timedelta(minutes=3)).isoformat(),'tables':[[['勝式','組番','払戻金'],['3連複','1 = 2 = 3','¥500']],[['返還'],['']]]}
assert result(raw,c)==('1-2-3',500)
assert result(dict(raw,fetched_at=n.isoformat()),c) is None
assert result(dict(raw,tables=raw['tables']+[[['返還'],['1']]]),c) is None
rules=[('base',i,j) for i in range(1,10) for j in range(4)]
wk=SimpleNamespace(RULES=rules,rule_key=lambda *x:':'.join(map(str,x)),week_start=lambda d:d,candidates=lambda *x:{':'.join(map(str,r)):None for r in rules},select=lambda rows,d:dict(week_start=str(d),settled_races=len(rows),venues={'1':dict(rule=None,prior_bets=0,prior_score=None,status='insufficient_prior_bets')}))
with TemporaryDirectory() as t:
    root=Path(t);p=plan(root,root,c.date(),wk,lambda:n)
    assert p['settled_races']==0 and len(p['missing_observation_days'])==28
    rec={'slot':10,'pages':{k:{'fetched_at':n.isoformat()} for k in ('odds3f','odds3t')}}
    args=(root/str(c.date()),'01-01',c,n,rec,None,1,None,wk,None,p,'2026-12-07','a','b')
    assert capture(*args,lambda:c)=={}
    x=capture(*args,lambda:n)
    assert len(x['candidates'])==36 and x['status']=='insufficient_prior_bets' and 'trifecta' not in x
    assert capture(*args,lambda:c)==x and 'candidates' not in display(x)
print('weekly prospective ledger tests passed')
