"""Common research database entry point. Default operations use stored data only."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sqlite3

from unified.handoff import compact,changes
from backtest import reconcile
from learning import CODE, audit, latest_plan
from models import ARCHIVE, BASE_DATA, PAIR, run_pair
from unified.archive import connect,verify
from unified.live import project as live_project
from unified.cache import cached
from unified.legacy import verify_import
from unified.review import review
from unified import evidence,triple
from unified.query import lookup,paired_cohort,NAMES
from unified.recovery_test import run as test_recovery
from unified.normalize import project
from unified.snapshots import import_refs,tips


def need_commit(sha):
    if subprocess.run(["git","cat-file","-e",sha+"^{commit}"],stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git","fetch","--depth=1","--no-tags","origin",sha],check=True)


def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def file_hash(name):
    return hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()


def generation(db,refs,report_dir):
    for sha in set(refs.values()):
        need_commit(sha)
    manifest=import_refs(db,refs,verify_payloads=False)
    plan=latest_plan(db,refs)
    extra=[BASE_DATA,PAIR,ARCHIVE,CODE,triple.ENGINE,*triple.SOURCES]
    if plan:
        extra+=["quant-shadow-results@"+plan["source_result_commit"]]
        extra += [k+"@"+v for k,v in plan["history_commits"].items()]
    for gen in set(extra):
        ref,sha=gen.split("@")
        need_commit(sha)
        if not db.execute("SELECT 1 FROM snapshots WHERE generation=?",(gen,)).fetchone():
            import_refs(db,{ref:sha},verify_payloads=False)
    m1=verify_import(db)
    project(db)
    live_project(db)
    evidence.project(db)
    orders=evidence.ordered(db,"boatrace-live@"+refs["boatrace-live"])
    test_recovery()
    branch="three-model-replay-20261204"
    replay_gen=branch+"@"+refs[branch]
    inputs=[row[0] for row in db.execute("SELECT sha FROM sources WHERE generation=? AND path IN ('three_model_report.json','annual_race_ledger.csv.gz') ORDER BY path",(replay_gen,))]
    scores=cached(db,"annual-ledger-reconciliation",[file_hash("backtest.py"),*inputs],lambda:reconcile(db,replay_gen))
    learning=cached(db,"frozen-venue-plan-audit",[file_hash("learning.py"),plan],lambda:audit(db,plan))
    info={name:db.execute("SELECT count(*) FROM "+name).fetchone()[0] for name in
          ["objects","sources","races","entries","finishes","payouts","observations","live_records","ledger","forecasts","preview","research_catalog","study_races","legacy_v02"]}
    unique_days,venues,first,last=db.execute("SELECT count(DISTINCT day),count(DISTINCT venue),min(day),max(day) FROM races").fetchone()
    verify(db)
    summary=dict(counts=info,days=unique_days,venues=venues,first=first,last=last,flat_stake=scores["all"]["all"],
                 ordered_reference=orders,legacy_parity=m1,research_questions=review(plan),learning=learning,status="research_checkpoint",issues=[
                 "M1 A and B are original retrospective trio studies; B ledger has no per-ticket order",
                 "Annual ledger coverage differs by model and observation type",
                 "Native variants use different observation times; scheduled handover awaits approval"])
    report_dir.mkdir(parents=True,exist_ok=True)
    save(report_dir/"backtest.json",scores)
    save(report_dir/"summary.json",summary)
    (report_dir/"handoff.json").write_bytes(json.dumps(compact(summary),ensure_ascii=False,separators=(",",":")).encode())
    manifest.update(restored_release=os.environ.get("RESTORED_TAG"),extra_pins=sorted(set(extra)),counts=info,code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),run_id=os.environ.get("GITHUB_RUN_ID"),
        status="research_checkpoint",complete=False)
    save(report_dir/"manifest.json",manifest)
    return summary


def pair_result(db,refs,baseline):
    pins=[BASE_DATA] if baseline else [refs["boatrace-data"],refs["backfill-2026-odds"],
        db.execute("SELECT max(day) FROM races").fetchone()[0]]
    code=hashlib.sha256(Path(__file__).with_name("models.py").read_bytes()
        +Path(__file__).with_name("unified").joinpath("paired_capture.py").read_bytes()).hexdigest()
    return cached(db,"native-paired-replay",[code,*pins],lambda:run_pair(db,refs,baseline))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["build","verify","backtest","learning","pair-replay","predictions","compare","handoff","native-replay"])
    p.add_argument("--db",type=Path,default=Path("boatrace_master.sqlite"))
    p.add_argument("--manifest",type=Path)
    p.add_argument("--out",type=Path,default=Path("unified-output"))
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--model",nargs="+",choices=list(NAMES),default=list(NAMES))
    p.add_argument("--public-checkout",type=Path)
    p.add_argument("--legacy-study",choices=["A","B"],default="A")
    p.add_argument("--day")
    p.add_argument("--venue",type=int,choices=range(1,25))
    p.add_argument("--race",type=int,choices=range(1,13))
    p.add_argument("--previous-hash")
    args=p.parse_args()
    if args.action=="handoff":
        print(json.dumps(changes(json.loads((args.out/"handoff.json").read_text()),args.previous_hash),ensure_ascii=False,separators=(",",":")))
        return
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
            elif args.action=="native-replay":
                out={}
                if "M1" in args.model:
                    out["M1"]=verify_import(db)
                if set(args.model)&{"M2","M3","M5"}:
                    out["M2/M3/M5"]=triple.replay(db,args.public_checkout)
                if "M4" in args.model:
                    out["M4"]=pair_result(db,refs,False)["coverage"]
            elif args.action=="predictions":
                if not all((args.day,args.venue,args.race)):
                    p.error("predictions requires --day, --venue and --race")
                out=lookup(db,refs,args.model,(args.day,args.venue,args.race))
            elif args.action=="compare":
                out=paired_cohort(db,refs,args.model,args.legacy_study)
            elif args.action=="backtest":
                name="three-model-replay-20261204"
                out=reconcile(db,name+"@"+refs[name])
            elif args.action=="learning":
                out=audit(db,latest_plan(db,refs))
            else:
                out=pair_result(db,refs,args.baseline)
            print(json.dumps(out,ensure_ascii=False,allow_nan=False))
        finally:
            db.close()


if __name__=="__main__":
    main()
