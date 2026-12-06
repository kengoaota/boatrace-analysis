"""Common research database entry point. Default operations use stored data only."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sqlite3

from backtest import reconcile
from learning import audit, latest_plan
from models import BASE_DATA, run_pair
from unified.archive import connect,verify
from unified.normalize import project
from unified.snapshots import import_refs,tips


def need_commit(sha):
    if subprocess.run(["git","cat-file","-e",sha+"^{commit}"],stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git","fetch","--depth=1","--no-tags","origin",sha],check=True)


def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def generation(db,refs,report_dir):
    for sha in set(refs.values()):
        need_commit(sha)
    manifest=import_refs(db,refs)
    plan=latest_plan(db,refs)
    extra=[BASE_DATA]
    if plan:
        extra+=["quant-shadow-results@"+plan["source_result_commit"]]
        extra += [k+"@"+v for k,v in plan["history_commits"].items()]
    for gen in set(extra):
        ref,sha=gen.split("@")
        need_commit(sha)
        if not db.execute("SELECT 1 FROM snapshots WHERE generation=?",(gen,)).fetchone():
            import_refs(db,{ref:sha})
    project(db)
    branch="three-model-replay-20261204"
    scores=reconcile(db,branch+"@"+refs[branch])
    learning=audit(db,plan)
    info={name:db.execute("SELECT count(*) FROM "+name).fetchone()[0] for name in
          ["objects","sources","races","entries","finishes","payouts","observations","live_records","ledger"]}
    unique_days,venues,first,last=db.execute("SELECT count(DISTINCT day),count(DISTINCT venue),min(day),max(day) FROM races").fetchone()
    verify(db)
    summary=dict(counts=info,days=unique_days,venues=venues,first=first,last=last,flat_stake=scores["all"]["all"],
                 learning=learning,status="research_checkpoint",issues=[
                 "M1 v0.2 original formula and reference outputs unverified; previous is v0.3-E",
                 "Annual ledger coverage differs by model and observation type",
                 "Five-model same-cohort parity and scheduled handover pending"])
    report_dir.mkdir(parents=True,exist_ok=True)
    save(report_dir/"backtest.json",scores)
    save(report_dir/"summary.json",summary)
    manifest.update(extra_pins=sorted(set(extra)),counts=info,code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),run_id=os.environ.get("GITHUB_RUN_ID"),
        status="research_checkpoint",complete=False)
    save(report_dir/"manifest.json",manifest)
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["build","verify","backtest","learning","pair-replay"])
    p.add_argument("--db",type=Path,default=Path("boatrace_master.sqlite"))
    p.add_argument("--manifest",type=Path)
    p.add_argument("--out",type=Path,default=Path("unified-output"))
    p.add_argument("--baseline",action="store_true")
    args=p.parse_args()
    if args.action!="build" and not args.db.is_file():
        p.error("The verified research database is required")
    with args.db.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        db=connect(args.db)
        try:
            refs=json.loads(args.manifest.read_text())["refs"] if args.manifest else tips()
            if args.action=="build":
                out=generation(db,refs,args.out)
            elif args.action=="verify":
                out=verify(db)
            elif args.action=="backtest":
                name="three-model-replay-20261204"
                out=reconcile(db,name+"@"+refs[name])
            elif args.action=="learning":
                out=audit(db,latest_plan(db,refs))
            else:
                out=run_pair(db,refs,args.baseline)
            print(json.dumps(out,ensure_ascii=False,allow_nan=False))
        finally:
            db.close()


if __name__=="__main__":
    main()
