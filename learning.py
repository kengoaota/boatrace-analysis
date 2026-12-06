"""Audit the production-generated prospective research plan at its original input commits."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unified.pinned import restore

CODE="quant-continuity-20261206@bff3796423e226d18da0648b6731541261009a2e"
WEEK="generations/v3.0-weekly-live-20261205"

# Isolate the original module imports from the current checkout and restore precisely the
# results commit that was visible when the plan was first frozen.
WORKER="""
import json,sys
from pathlib import Path
from datetime import date,timedelta
root=Path.cwd()
sys.path.insert(0,str(root/'generations/v3.0-weekly-live-20261205'))
sys.path.insert(0,str(root/'generations/v3.0-automation-repair-20261205'))
import archives,autolearn,weekly
plan=json.loads((root/'expected.json').read_text())
day=date.fromisoformat(plan['date'])
paths=sorted(p for p in (root/'shadow').glob('*/autolearn-plan.json') if p.parent.name<str(day))
old=json.loads(paths[-1].read_text()) if paths else None
lo=day-timedelta(days=autolearn.TRAIN+autolearn.HOLDOUT+2)
for v in (old or {}).get('venues',{}).values():
    if v.get('pending'):lo=min(lo,date.fromisoformat(v['pending']['start']))
rows,missing=weekly.settled(root/'raw',root,day,archives,start=day,lo=lo)
actual=autolearn.build(rows,day,old)
if any(actual[k]!=plan[k] for k in actual) or missing!=plan['missing_observation_days']:
    raise ValueError('Frozen learning plan mismatch')
print(json.dumps({'date':str(day),'venues':len(actual['venues']),'settled':len(rows),
 'decisions':{k:v['decision'] for k,v in actual['venues'].items()},'missing_days':len(missing)}))
"""


def latest_plan(db,refs):
    gen="quant-shadow-results@"+refs["quant-shadow-results"]
    row=db.execute("""SELECT payload FROM sources JOIN objects USING(sha)
        WHERE generation=? AND path GLOB 'shadow/????-??-??/autolearn-plan.json'
        ORDER BY path DESC LIMIT 1""",(gen,)).fetchone()
    return json.loads(row[0]) if row else None


def audit(db,plan):
    if plan is None:
        return {"status":"awaiting saved plan"}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for pattern in [WEEK+"/*.py","generations/v3.0-saved-input-connector-20261205/connect_saved.py",
                        "generations/v3.0-automation-repair-20261205/archives.py"]:
            if not restore(db,CODE,root,pattern):
                raise ValueError("Missing original learning program")
        for ref,sha in plan["history_commits"].items():
            restore(db,ref+"@"+sha,root/"raw","raw/*/*.lzh",strip=True)
        restore(db,"quant-shadow-results@"+plan["source_result_commit"],root,"shadow/*")
        (root/"expected.json").write_text(json.dumps(plan))
        subprocess.run([sys.executable,str(root/WEEK/"test_autolearn.py")],check=True,cwd=root)
        return json.loads(subprocess.check_output([sys.executable,"-c",WORKER],cwd=root))
