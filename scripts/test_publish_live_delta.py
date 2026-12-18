"""Synthetic remote race: concurrent odds and pending local result must survive."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from publish_live_delta import merge, main

def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],stderr=subprocess.STDOUT).decode().strip()

def write(root,path,data):
    p=root/path
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data))

def commit(root):
    git(root,"add",".")
    git(root,"-c","user.name=test","-c","user.email=test@example.invalid","commit","-m","test")
    return git(root,"rev-parse","HEAD")

assert merge({"old":1,"x":0},{"old":1,"x":0,"remote":2},{"x":3})=={"old":1,"x":3,"remote":2}
with tempfile.TemporaryDirectory() as d:
    d=Path(d)
    remote=d/"remote.git"; remote.mkdir(); git(remote,"init","--bare")
    a=d/"a"; a.mkdir(); git(a,"init","-b","boatrace-live"); git(a,"remote","add","origin",str(remote))
    timed="live/2026-12-18/timed/01-01/1000-08.json"
    results="live/2026-12-18/results/01-01.json"
    schedule="live/2026-12-18/schedule.json"
    def snapshot(key):
        return {"deadline":"2026-12-18T10:00:00+09:00","slot":8,"pages":{key:{"status":"saved","valid_quotes":30}},"required_pages":[key],"status":"complete"}
    write(a,timed,snapshot("beforeinfo")); write(a,schedule,{"races":{"01-01":{"status":"scheduled"}}})
    base=commit(a); git(a,"push","-u","origin","boatrace-live")
    b=d/"b"; git(d,"clone","-b","boatrace-live",str(remote),str(b))
    write(b,timed,snapshot("odds2tf")); write(b,schedule,{"races":{"01-01":{"status":"scheduled"},"02-01":{"status":"scheduled"}}})
    commit(b); git(b,"push")
    write(a,timed,snapshot("odds3t")); write(a,results,{"status":"confirmed"}); write(a,schedule,{"races":{"01-01":{"status":"result_posted"}}})
    head=commit(a)
    # Concurrently dirty file must not prevent uploading the earlier commit or be touched.
    write(a,schedule,{"races":{"01-01":{"status":"new_local_update"}}})
    main(str(a),base,head)
    assert git(a,"rev-parse","HEAD")==head
    assert json.loads((a/schedule).read_text())["races"]["01-01"]["status"]=="new_local_update"
    assert json.loads(git(a,"show","origin/boatrace-live:"+results))["status"]=="confirmed"
    assert set(json.loads(git(a,"show","origin/boatrace-live:"+timed))["pages"])=={"odds2tf","odds3t"}
    assert json.loads(git(a,"show","origin/boatrace-live:"+schedule))["races"]=={"01-01":{"status":"result_posted"},"02-01":{"status":"scheduled"}}
    old=git(a,"rev-parse","origin/boatrace-live")
    main(str(a),base,head)
    assert git(a,"rev-parse","origin/boatrace-live")==old
print("Concurrent publication and dirty collector isolation PASS")
