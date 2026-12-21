"""Common change gate for saved-data recorders. No network, prediction or pickle.
Use Git tree object IDs for real inputs, not the branch's changing status heartbeat.
Clock transitions are inputs too; unchanged files must not suppress a new race window.
"""
import argparse, hashlib, json, subprocess, tempfile
from datetime import datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

JST=ZoneInfo("Asia/Tokyo")
INPUTS=frozenset(("schedule.json","timed","exhibition_live","morning_entries",
                  "recovery_entries","archive_entries","results"))
def tree(repo,ref):
    p=subprocess.run(["git","-C",str(repo),"ls-tree","-z",ref],check=True,capture_output=True)
    out={}
    for entry in p.stdout.split(b"\0"):
        if not entry:continue
        meta,name=entry.split(b"\t",1)
        out[name.decode()]=meta.decode().split()[2]
    return out
def phase(schedule,now):
    out=[]
    for key,r in sorted(schedule.items()):
        try:cut=datetime.fromisoformat(f"{now.date()}T{r['deadline_jst']}:00+09:00")
        except (KeyError,TypeError,ValueError):continue
        # All legacy/new model time windows: 20, 15, 12, 10, 8, cutoff, final sweep.
        # Include only transition events rather than reloading history each minute.
        out.append([key,cut.isoformat(),sum(now>=cut+timedelta(minutes=m)
                   for m in (-20,-15,-12,-11,-10,-9,-8,0,15))])
    return [str(now.date()),now.hour>=8,out]
def signature(repo,now,state,mode):
    # Include every prior live date: a late historical repair is a real change.
    days=tree(repo,"HEAD:live")
    inputs=[]
    for d in sorted(days):
        try:dd=datetime.fromisoformat(d).date()
        except ValueError:continue
        if dd>now.date():continue
        children=tree(repo,"HEAD:live/"+d)
        inputs.append([d,sorted((n,h) for n,h in children.items() if n in INPUTS)])
    p=Path(repo)/"live"/str(now.date())/"schedule.json"
    if p.exists():
        raw=json.loads(p.read_text());schedule=raw.get("races",{})
        if not isinstance(schedule,dict):raise ValueError("invalid schedule")
    else:schedule={}
    payload=[1,mode,inputs,state,phase(schedule,now)]
    if mode == "independent":payload.append([now.hour,now.minute//30])
    return hashlib.sha256(json.dumps(payload,separators=(",",":"),sort_keys=True).encode()).hexdigest()
SETTLEMENT_INPUTS=("schedule.json","results","flexible_market_trifecta")
def local_settlement_signature(root):
    """Local atomic observation revisions; no file contents or generated score files."""
    parts=[]
    for name in SETTLEMENT_INPUTS:
        path=root/name
        files=([path] if path.is_file() else sorted(path.rglob("*.json")))
        for p in files:
            try:
                st=p.stat()
                parts.append((str(p.relative_to(root)),st.st_size,st.st_mtime_ns,st.st_ino))
            except FileNotFoundError:continue
    return hashlib.sha256(json.dumps(parts,separators=(",",":")).encode()).hexdigest()
def test():
    t=datetime(2026,12,9,9,35,tzinfo=JST)
    s={"22-01":{"deadline_jst":"10:00","status":"scheduled"}}
    assert phase(s,t)==phase(s,t+timedelta(minutes=4))
    assert phase(s,t)!=phase(s,t+timedelta(minutes=5))
    assert phase(s,t+timedelta(minutes=12))!=phase(s,t+timedelta(minutes=13))
    assert phase(s,t+timedelta(minutes=13))!=phase(s,t+timedelta(minutes=14))
    assert phase(s,t+timedelta(minutes=15))!=phase(s,t+timedelta(minutes=16))
    assert phase(s,t+timedelta(minutes=24))!=phase(s,t+timedelta(minutes=25))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        def git(*args):
            subprocess.run(["git","-C",tmp,*args],check=True,capture_output=True)
        git("init","-q");git("config","user.name","test");git("config","user.email","test@example.invalid")
        day=p/"live"/"2026-12-09";day.mkdir(parents=True)
        (day/"schedule.json").write_text(json.dumps({"races":s}))
        (day/"collector_status.json").write_text("heartbeat A")
        git("add",".");git("commit","-qm","initial")
        base=signature(p,t,["state"],"independent")
        (day/"collector_status.json").write_text("heartbeat B")
        git("add",".");git("commit","-qm","heartbeat only")
        assert signature(p,t,["state"],"independent")==base
        assert signature(p,t+timedelta(minutes=5),["state"],"independent")!=base
        assert signature(p,t,["new-state"],"independent")!=base
        (day/"results").mkdir();(day/"results"/"22-01.json").write_text("{}")
        git("add",".");git("commit","-qm","result")
        assert signature(p,t,["state"],"independent")!=base
        local=local_settlement_signature(day)
        (day/"backtest_day.json").write_text("{}")
        assert local_settlement_signature(day)==local
        (day/"prediction_timed").mkdir()
        (day/"prediction_timed"/"22-01.json").write_text("{}")
        assert local_settlement_signature(day)==local
        (day/"flexible_market_trifecta").mkdir()
        (day/"flexible_market_trifecta"/"22-01.json").write_text("{}")
        assert local_settlement_signature(day)!=local
    print("PASS: shared input digest, status-only no-op, clock transition, state and result changes")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path)
    p.add_argument("--mode",default="live")
    p.add_argument("--state",action="append",default=[])
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:test()
    else:print(signature(a.repo,datetime.now(JST),a.state,a.mode))

