"""Index immutable remote branch tips using shared Git objects, without worktrees."""
import hashlib
import json
import subprocess
from contextlib import contextmanager

from .archive import verify


def git(*args):
    return subprocess.check_output(["git", *args])


def tips(remote="origin"):
    prefix = f"refs/remotes/{remote}/"
    lines = git("for-each-ref", "--format=%(refname) %(objectname) %(symref)", prefix)
    return {ref[len(prefix):]: sha for ref, sha, sym in
            (line.split(" ", 2) for line in lines.decode().splitlines()) if not sym}


@contextmanager
def reader():
    proc = subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)
    try:
        def read(oid):
            proc.stdin.write(oid.encode() + b"\n")
            proc.stdin.flush()
            actual, kind, size = proc.stdout.readline().split()
            data = proc.stdout.read(int(size))
            if (kind != b"blob" or actual.decode() != oid or len(data) != int(size)
                    or proc.stdout.read(1) != b"\n"
                    or hashlib.sha1(b"blob " + size + b"\0" + data).hexdigest() != oid):
                raise ValueError(f"Invalid Git blob {oid}")
            return data
        yield read
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.wait()


def import_refs(db, refs, *, verify_payloads=True):
    if not refs:
        raise ValueError("No pinned remote branches")
    db.execute("CREATE TABLE IF NOT EXISTS git_objects(oid TEXT PRIMARY KEY, sha TEXT NOT NULL REFERENCES objects)")
    db.execute("CREATE TABLE IF NOT EXISTS snapshots(generation TEXT PRIMARY KEY, files INTEGER NOT NULL)")
    known = dict(db.execute("SELECT oid,sha FROM git_objects"))
    with reader() as read:
        for ref, commit in sorted(refs.items()):
            generation = f"{ref}@{commit}"
            if db.execute("SELECT 1 FROM snapshots WHERE generation=?", (generation,)).fetchone():
                continue
            rows = git("ls-tree", "-rz", commit).split(b"\0")[:-1]
            with db:
                for row in rows:
                    header, path = row.split(b"\t", 1)
                    mode, kind, oid = header.decode().split()
                    if kind != "blob":
                        raise ValueError(f"Unsupported tree entry {row!r}")
                    if oid not in known:
                        payload = read(oid)
                        sha = hashlib.sha256(payload).hexdigest()
                        db.execute("INSERT OR IGNORE INTO objects VALUES (?,?)", (sha, payload))
                        db.execute("INSERT INTO git_objects VALUES (?,?)", (oid, sha))
                        known[oid] = sha
                    name = path.decode()
                    db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?)", (generation,name,known[oid]))
                    if db.execute("SELECT sha FROM sources WHERE generation=? AND path=?", (generation,name)).fetchone()[0] != known[oid]:
                        raise ValueError(f"Immutable path conflict {generation}/{name}")
                db.execute("INSERT INTO snapshots VALUES (?,?)", (generation,len(rows)))
    counts = (verify(db) if verify_payloads else
              dict(db.execute("SELECT generation,count(*) FROM sources GROUP BY generation")))
    for gen, count in db.execute("SELECT generation,files FROM snapshots"):
        if counts.get(gen, 0) != count:
            raise ValueError(f"Tree count mismatch {gen}")
    return {"refs": refs, "archive_paths": sum(counts.values()),
            "unique_objects": len(known)}
