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

def raw_result(ranks,refund="",special=False):
    return {"status":"confirmed","tables":[[["着","枠","ボートレーサー"]]+[[rank,str(i),"1234"] for i,rank in enumerate(ranks,1)],[["返還"],[refund]],[["勝式","組番","払戻金"],["単勝","特払","¥70"]] if special else [["勝式","組番","払戻金"]]]}
assert confirmed_nonstandard(raw_result(["1","3","2","F","F","F"],"4 5 6"),"6艇の通常着順なし")
assert confirmed_nonstandard(raw_result(["欠","3","欠","欠","1","2"],"1 3 4"),"6艇の通常着順なし")
assert confirmed_nonstandard(raw_result(["3","1","4","2","5","6"],special=True),"7券種の通常払戻未照合")
assert not confirmed_nonstandard(raw_result(["1","3","2","F","F","F"]),"6艇の通常着順なし")
assert not confirmed_nonstandard(raw_result(["3","1","4","2","5","6"]),"7券種の通常払戻未照合")
assert not confirmed_nonstandard(raw_result(["3","1","4","2","5","6"],special=True),"entry/result identity mismatch")
print("explicit nonstandard result tests passed")
