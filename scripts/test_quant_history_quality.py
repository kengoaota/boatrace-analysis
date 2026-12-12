from quant_history_quality import *
assert classify([])==FULL
r=[["2026-12-08",k,REASON] for k in ("10-01","10-02","14-01","14-02")]
assert classify(r)==PARTIAL
assert classify(r+[["2026-12-08","14-03",REASON]])==BLOCK
assert classify([["2026-12-08","10-01","entry/result identity mismatch"]])==BLOCK
assert classify(r+r)==BLOCK
days=[{"day":"2026-12-08","missing":[x[1:] for x in r]}]
m=dict(status=PARTIAL,days=days,history_through="2026-12-12",source_commit="x",history_missing=r)
s=dict(history_status=PARTIAL,history_through="2026-12-12",source_commit="x",history_missing=r,histories=[[1,1,[]]])
assert history_status(m,s,"2026-12-12")==PARTIAL
assert history_status(m,s,"2026-12-13")==BLOCK
assert history_status(m,dict(s,history_missing=[]),"2026-12-12")==BLOCK
assert history_status(dict(m,status=FULL),s,"2026-12-12")==BLOCK
print("limited historical omission tests passed")
