"""Bounded monitor guard; no network requests or prediction calculations."""
import json,sys
from datetime import datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
JST=ZoneInfo("Asia/Tokyo")
def active(races,now):
    if not 5<=now.hour<23:return False
    if not races:return True  # wait for today's schedule
    times=[]
    for r in races.values():
        if r.get("status") in ("cancelled","canceled","abandoned"):continue
        try:times.append(datetime.fromisoformat(f"{now.date()}T{r['deadline_jst']}:00+09:00"))
        except (KeyError,ValueError,TypeError):return True
    return bool(times and now<=max(times)+timedelta(minutes=15))
def self_test():
    t=datetime(2026,12,8,18,0,tzinfo=JST)
    assert active({},t)
    assert active({},t.replace(hour=5,minute=15))
    assert not active({},t.replace(hour=4,minute=59))
    assert active({"a":{"deadline_jst":"18:05","status":"scheduled"}},t)
    assert active({"a":{"deadline_jst":"17:55","status":"finished"}},t)
    assert not active({"a":{"deadline_jst":"17:30","status":"finished"}},t)
    assert not active({},t.replace(hour=23))
    assert not active({"a":{"deadline_jst":"18:10","status":"cancelled"}},t)
    print("monitor window tests passed")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test();raise SystemExit(0)
    now=datetime.now(JST)
    try:r=json.loads((Path(sys.argv[1])/str(now.date())/"schedule.json").read_text()).get("races",{})
    except (OSError,ValueError):r={}
    raise SystemExit(0 if active(r,now) else 1)
