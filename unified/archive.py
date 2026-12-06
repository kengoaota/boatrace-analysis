"""Lossless research archive importer; does not replace model calculations."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

def connect(path):
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("CREATE TABLE IF NOT EXISTS objects (sha TEXT PRIMARY KEY, payload BLOB NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS sources (generation TEXT NOT NULL, path TEXT NOT NULL, sha TEXT NOT NULL REFERENCES objects(sha), PRIMARY KEY(generation,path))")
    return db

def ingest(db, root, generation):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Missing source directory")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink() and ".git" not in p.relative_to(root).parts and p.suffix not in {".pyc"} and p.resolve() not in {Path(row[2]).resolve() for row in db.execute("PRAGMA database_list") if row[2]})
    with db:
        for p in files:
            name = p.relative_to(root).as_posix()
            payload = p.read_bytes()
            sha = hashlib.sha256(payload).hexdigest()
            old = db.execute("SELECT sha FROM sources WHERE generation=? AND path=?", (generation,name)).fetchone()
            if old and old[0] != sha:
                raise ValueError("Immutable generation conflict: "+name)
            db.execute("INSERT OR IGNORE INTO objects VALUES (?,?)", (sha,payload))
            db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?)", (generation,name,sha))
    return len(files)

def verify(db):
    if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("Database integrity failure")
    for sha,payload in db.execute("SELECT sha,payload FROM objects"):
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError("Payload hash mismatch")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Broken source reference")
    return dict(db.execute("SELECT generation,count(*) FROM sources GROUP BY generation"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="boatrace_master.sqlite")
    sub = parser.add_subparsers(dest="action", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("root")
    imp.add_argument("generation")
    sub.add_parser("verify")
    args = parser.parse_args()
    db = connect(args.db)
    try:
        if args.action == "import":
            ingest(db,args.root,args.generation)
        print(json.dumps(verify(db),ensure_ascii=False))
    finally:
        db.close()

if __name__ == "__main__":
    main()
