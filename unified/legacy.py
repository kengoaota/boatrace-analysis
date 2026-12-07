"""Verify the two original v0.2 trio studies before importing their settled rows."""
import csv
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

from unified.cache import cached

SHA="32e1c0c1d2563c26ac8a096219ad3d19c32e9766c4bf5f6b0db519af635bd089"
STUDIES={"A":("venue_v02.py","v02_ledger.csv"),"B":("venue_odds_v02.py","v02_odds_ledger.csv")}


def verify_import(db):
    def run():
        payload=db.execute("SELECT payload FROM objects WHERE sha=?",(SHA,)).fetchone()[0]
        if hashlib.sha256(payload).hexdigest()!=SHA:
            raise ValueError("M1 source archive mismatch")
        db.execute("""CREATE TABLE IF NOT EXISTS legacy_v02(study TEXT,day TEXT,venue INTEGER,
            race INTEGER,prediction TEXT,result TEXT,stake INTEGER,paid INTEGER,
            PRIMARY KEY(study,day,venue,race)) WITHOUT ROWID""")
        counts={}
        with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(io.BytesIO(payload)) as archive:
            root=Path(work)
            for item in archive.namelist():
                if Path(item).name!=item:
                    raise ValueError("Unexpected v0.2 archive member")
                (root/item).write_bytes(archive.read(item))
            for study,(script,ledger) in STUDIES.items():
                # Require newly written output, even if the supplied original was valid.
                (root/ledger).unlink()
                subprocess.run([sys.executable,script],cwd=root,check=True,stdout=subprocess.DEVNULL,
                               env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
                expected=list(csv.DictReader(io.StringIO(archive.read(ledger).decode("utf-8-sig"))))
                actual=list(csv.DictReader((root/ledger).read_text(encoding="utf-8-sig").splitlines()))
                if actual!=expected:
                    raise ValueError(f"M1 {study} native predictions or settlement mismatch")
                db.executemany("INSERT INTO legacy_v02 VALUES(?,?,?,?,?,?,?,?)",(
                    (study,datetime.strptime(r["date"],"%Y%m%d").date().isoformat(),int(r["venue"]),
                     int(r["race"]),r.get("prediction"),r.get("actual"),int(r["stake"]),int(r["return"]))
                    for r in actual))
                counts[study]=len(actual)
        return counts
    # Roll back both studies together, including when study B fails after A is imported.
    def atomic():
        with db:
            return run()
    return cached(db,"M1-native-ledger-parity",[SHA,1],atomic)
