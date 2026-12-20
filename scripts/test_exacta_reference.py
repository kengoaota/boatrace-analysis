import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datetime import datetime,timedelta
from tempfile import TemporaryDirectory
from copy import deepcopy
from model.exacta_reference import *
cut=stamp("2026-12-14T12:00:00+09:00")
now=cut-timedelta(minutes=10)
def book(keys):
    return dict(status="saved",deadline=cut.isoformat(),fetched_at=now.isoformat(),publisher_at=now.isoformat(),odds={k:10. for k in sorted(keys)})
q=book(PAIRS);q["closing"]=False;q["odds"]["2-1"]=2.
t=book(TRIPLES)
for k in t["odds"]:
    if k.startswith("3-1-"):t["odds"][k]=2.
record=dict(slot=10,deadline=cut.isoformat(),pages={"odds2tf":{"exacta":q},"odds3t":t})
p=build(record,"23-01",cut,now)
assert p["methods"]["exacta_market"]["ranked"][0]["combination"]=="2-1"
assert p["methods"]["trifecta_market_marginal"]["ranked"][0]["combination"]=="3-1"
assert build(record,"23-01",cut,cut) is None
bad=deepcopy(record);bad["pages"]["odds2tf"]["exacta"]["closing"]=True
assert set(build(bad,"23-01",cut,now)["methods"])=={"trifecta_market_marginal"}
bad=deepcopy(record);bad["pages"]["odds2tf"]["exacta"]["odds"].pop("3-1")
bad["pages"]["odds2tf"]["exacta"]["status"]="partial"
partial=build(bad,"23-01",cut,now)
assert set(partial["methods"])=={"trifecta_market_marginal"}
assert partial["methods"]["trifecta_market_marginal"]["ranked"][0]["odds"] is None
only3=deepcopy(record);only3["pages"].pop("odds2tf")
assert set(build(only3,"23-01",cut,now)["methods"])=={"trifecta_market_marginal"}
only2=deepcopy(record);only2["pages"].pop("odds3t")
assert set(build(only2,"23-01",cut,now)["methods"])=={"exacta_market"}
assert build({"slot":10,"deadline":cut.isoformat(),"pages":{}},"23-01",cut,now) is None
raw={"status":"confirmed","fetched_at":(cut+timedelta(minutes=10)).isoformat(),"tables":[[["勝式","組番","払戻金","人気"],["2連単","2 - 1","¥1,230","1"]]]}
assert settle("2-1",raw)==(1230,1,0)
assert settle("1-2",raw)==(0,0,0)
assert settle("1-2",{"status":"cancelled"})==(100,0,1)
with TemporaryDirectory() as d:
    root=Path(d)/"2026-12-14";root.mkdir()
    write_json(root/"schedule.json",{"races":{"23-01":{"deadline_jst":"12:00","status":"scheduled"}}})
    write_json(root/"timed"/"23-01"/"1200-10.json",bad)
    tick(root,lambda:now)
    initial=read(root/"exacta_latest.json",{})["races"][0]["methods"]
    write_json(root/"timed"/"23-01"/"1200-10.json",record)
    tick(root,lambda:now+timedelta(seconds=20))
    old=read(root/"exacta_latest.json",{})
    assert old["races"][0]["methods"]["trifecta_market_marginal"]==initial["trifecta_market_marginal"]
    assert "exacta_market" in old["races"][0]["methods"]
    tick(root,lambda:now+timedelta(seconds=30))
    assert read(root/"exacta_latest.json",{})==old
    write_json(root/"results"/"23-01.json",raw)
    score(root)
    s=read(root/"exacta_backtest_day.json",{})["metrics"]["exacta_market_top1"]
    assert (s["settled"],s["hits"],s["stake"],s["revenue"],s["roi"])==(1,1,100,1230,1230.)
# Earlier complete observations are separately labelled, never masquerade as 10-minute inputs.
early=deepcopy(record);early["slot"]=15
for quote in (early["pages"]["odds2tf"]["exacta"],early["pages"]["odds3t"]):
    quote["fetched_at"]=quote["publisher_at"]=(cut-timedelta(minutes=15)).isoformat()
assert build(early,"23-01",cut,now) is None
assert set(build(early,"23-01",cut,now,slot=15)["methods"])=={"exacta_market_15m","trifecta_market_marginal_15m"}
with TemporaryDirectory() as d:
    root=Path(d)/"2026-12-14";root.mkdir()
    write_json(root/"schedule.json",{"races":{"23-01":{"deadline_jst":"12:00","status":"scheduled"}}})
    write_json(root/"timed"/"23-01"/"1200-15.json",early)
    tick(root,lambda:now)
    first=read(root/"exacta_latest.json",{})["races"][0]["methods"]
    assert set(first)=={"exacta_market_15m","trifecta_market_marginal_15m"}
    write_json(root/"timed"/"23-01"/"1200-10.json",record)
    tick(root,lambda:now+timedelta(seconds=20))
    final=read(root/"exacta_latest.json",{})["races"][0]["methods"]
    assert set(final)==set(METHODS)
    assert all(final[k]==v for k,v in first.items())
    write_json(root/"results"/"23-01.json",raw)
    score(root)
    assert read(root/"exacta_backtest_day.json",{})["metrics"]["exacta_market_15m_top1"]["hits"]==1
# When both books are ready on the first pass, all four methods are recorded.
with TemporaryDirectory() as d:
    root=Path(d)/"2026-12-14";root.mkdir()
    write_json(root/"schedule.json",{"races":{"23-01":{"deadline_jst":"12:00","status":"scheduled"}}})
    write_json(root/"timed"/"23-01"/"1200-10.json",record)
    write_json(root/"timed"/"23-01"/"1200-15.json",early)
    tick(root,lambda:now)
    first=read(root/"exacta_latest.json",{})
    assert set(first["races"][0]["methods"])==set(METHODS)
    tick(root,lambda:now+timedelta(seconds=20))
    assert read(root/"exacta_latest.json",{})==first
    assert first["races"][0]["methods"]["exacta_market_15m"]["source_slot"]==15
# A late-arriving 15-minute book may add only the missing methods inside the window.
with TemporaryDirectory() as d:
    root=Path(d)/"2026-12-14";root.mkdir()
    write_json(root/"schedule.json",{"races":{"23-01":{"deadline_jst":"12:00","status":"scheduled"}}})
    write_json(root/"timed"/"23-01"/"1200-10.json",record)
    tick(root,lambda:now)
    first=read(root/"exacta_latest.json",{})["races"][0]["methods"]
    write_json(root/"timed"/"23-01"/"1200-15.json",early)
    tick(root,lambda:now+timedelta(seconds=20))
    final=read(root/"exacta_latest.json",{})["races"][0]["methods"]
    assert set(final)==set(METHODS)
    assert all(final[k]==v for k,v in first.items())
order=list(itertools.permutations(range(6),3))
probs=[.25 if row[:2]==(2,0) else 0. for row in order]
ranked_all=model_pair_rank_all(probs,order)
assert len(ranked_all)==30 and len({row["combination"] for row in ranked_all})==30
assert model_pair_rank(probs,order)==ranked_all[:5]
assert ranked_all[0]=={"combination":"3-1","model_probability":1.,"odds":None}
print("exacta forward freeze, complete book, cutoff and payout tests passed")
