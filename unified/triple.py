"""Run the archived M2/M3/M5 engine against immutable source and data versions."""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from unified.cache import cached
from unified.pinned import restore

ENGINE="three-model-replay-20261204@5b024fd867d515aeff09f5e2e65244826f5d75aa"
PUBLIC="576d1cee3498043207bec0d8915f422e608aa0eb"
SOURCES=("research-archive@fa0d89f7d3a8938b016013ac47758167c2659ceb",
         "boatrace-data@453d2bc3729d86d29a6350275933d58c730cea18",
         "backfill-2026-odds@b5bd163887859036fb613aeecffb9092f9c8c70d",
         "boatrace-live@45afb5e3281a9a302799f0765e88141a20617835")


def identity():
    worker=Path(__file__).with_name("triple_worker.py")
    signature=[ENGINE,PUBLIC,*SOURCES,hashlib.sha256(worker.read_bytes()).hexdigest()]
    return worker,signature,hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def has_pairs(db):
    exists=db.execute("SELECT 1 FROM sqlite_master WHERE name='external_pairs'").fetchone()
    return bool(exists and db.execute("SELECT 1 FROM external_pairs WHERE signature=?",(identity()[2],)).fetchone())


def replay(db,external):
    worker,signature,key=identity()
    db.execute("""CREATE TABLE IF NOT EXISTS external_pairs(signature TEXT PRIMARY KEY,
        source_commit TEXT,sha TEXT REFERENCES objects)""")
    def run():
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for pattern in ["model/*","scripts/replay_three_models.py","scripts/replay_adaptive_portfolio.py",
                            "collect_live.py","generations/v3.0/quant_v3_report.json","annual_race_ledger.csv.gz"]:
                if not restore(db,ENGINE,root,pattern):
                    raise ValueError(f"Missing pinned engine files: {pattern}")
            for src in SOURCES[:2]:
                restore(db,src,root,"raw/*/*.lzh")
            restore(db,SOURCES[2],root,"historical-odds/*")
            restore(db,SOURCES[3],root,"live/2026-12-04/*")
            (root/"expected.csv").write_bytes(gzip.decompress((root/"annual_race_ledger.csv.gz").read_bytes()))
            pair=root/"external-pairs.json.gz"
            row=db.execute("SELECT payload FROM external_pairs JOIN objects USING(sha) WHERE signature=?",(key,)).fetchone()
            if row:
                pair.write_bytes(row[0])
            elif not external or subprocess.check_output(["git","-C",str(external),"rev-parse","HEAD"],text=True).strip()!=PUBLIC:
                raise ValueError("The pinned public observation checkout is required for initial migration")
            previews=root/"previews"
            if not row:
                source=external/"data/previews"
                for market in ("od1","od3"):
                    files=list((source/market/"2026").glob("*/*.csv"))
                    if not files:
                        raise ValueError(f"Missing public observations {market}")
                    for src in files:
                        dst=previews/src.relative_to(source)
                        if dst.parent.name=="04" and dst.stem in {"24","25","26","27","28"}:
                            continue
                        dst.parent.mkdir(parents=True,exist_ok=True)
                        dst.symlink_to(src.resolve())
            for day in range(24,29):
                for suffix in (".json.gz",".manifest.json"):
                    (root/"historical-odds"/f"2026-04-{day}{suffix}").unlink(missing_ok=True)
            shutil.copyfile(worker,root/worker.name)
            output=subprocess.check_output([os.environ.get("NATIVE_REPLAY_PYTHON",sys.executable),worker.name],cwd=root,text=True,
                env={k:v for k,v in {**os.environ,"UNIFIED_PREVIEWS":str(previews)}.items() if k!="OPENBLAS_NUM_THREADS"})
            value=json.loads(output.splitlines()[-1])
            blob=pair.read_bytes()
            sha=hashlib.sha256(blob).hexdigest()
            with db:
                db.execute("INSERT OR IGNORE INTO objects VALUES(?,?)",(sha,blob))
                db.execute("INSERT OR IGNORE INTO external_pairs VALUES(?,?,?)",(key,PUBLIC,sha))
            return value
    return cached(db,"native-M2-M3-M5",signature,run)
