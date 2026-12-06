"""Run the existing M3/M4 chronological research replay with its exact source inputs."""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from unified.pinned import restore

PAIR="quant-portfolio-research-v2@3c8731b31267306e0e64cc574db4be56de59ca22"
ARCHIVE="research-archive@fa0d89f7d3a8938b016013ac47758167c2659ceb"
BASE_DATA="boatrace-data@45caca9ac08e7db1ee82cc8bf4d70117c3f00040"


def same_report(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(actual,dict):
        return actual.keys()==expected.keys() and all(same_report(actual[k],v) for k,v in expected.items())
    if isinstance(actual,list):
        return len(actual)==len(expected) and all(same_report(a,b) for a,b in zip(actual,expected))
    if isinstance(actual,float):
        # numpy versions can accumulate identical unit payouts in different orders.
        return abs(actual-expected)<=8*max(math.ulp(actual),math.ulp(expected))
    return actual==expected


def run_pair(db,refs,baseline=False):
    generation=BASE_DATA if baseline else "boatrace-data@"+refs["boatrace-data"]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for pattern in ("model/*.py","scripts/replay_quant_portfolio.py"):
            if not restore(db,PAIR,root,pattern):
                raise ValueError("Missing pinned replay code")
        for src in (ARCHIVE,generation):
            if not restore(db,src,root,"raw/*/*.lzh"):
                raise ValueError("Missing pinned B/K archives")
        odds=root/"historical-odds"
        odds.mkdir()
        if not baseline:
            restore(db,"backfill-2026-odds@"+refs["backfill-2026-odds"],root,"historical-odds/*")
        last="2026-12-05" if baseline else db.execute("SELECT max(day) FROM races").fetchone()[0]
        out=root/"report.json"
        subprocess.run([sys.executable,"-m","scripts.replay_quant_portfolio","--raw",str(root/"raw"),
                        "--odds",str(odds),"--start","2026-01-01","--end",last,"--eval-start","2026-01-01",
                        "--output",str(out)],cwd=root,env={**os.environ,"OPENBLAS_NUM_THREADS":"1"},
                       stdout=subprocess.DEVNULL,check=True)
        result=json.loads(out.read_text())
        if baseline:
            restore(db,PAIR,root,"no_odds_annual_report.json")
            expected=json.loads((root/"no_odds_annual_report.json").read_text())
            if not same_report(result,expected):
                raise ValueError("Native paired replay differs from pinned report")
        return result
