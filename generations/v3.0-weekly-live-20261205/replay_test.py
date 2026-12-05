"""Replay actual stored inputs solely for validating weekly inference."""
import sys,json
from pathlib import Path
from datetime import date
import weekly
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v3.0-entry-repair-20261205'))
import connect_verified as cv
original=cv.infer
plan=weekly.select([],date(2026,12,3))
def combined(x,v,record,entry,report,now,replay):
    r=original(x,v,record,entry,report,now,replay)
    c=weekly.candidates(x,v,record,report)
    assert len(c)==36
    fixed=c['global:15:0.9']
    assert (fixed is not None)==r['virtual_rule_pass']
    if fixed:
        assert fixed['combination']==r['combination']
        assert abs(fixed['expected_return']-r['expected_return'])<1e-12
    return weekly.attach(r,c,plan,v)
cv.infer=combined
cv.main()
