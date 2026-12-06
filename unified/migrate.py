"""Import pinned Git snapshots into the unified archive, without changing models."""
import argparse
import subprocess
import tempfile
from pathlib import Path
from archive import connect, ingest, verify

REFS = ("main", "quant-learning-state", "quant-portfolio-research-v2",
        "adaptive-venue-portfolio-v1", "annual-data-integration-2026",
        "backfill-2026-odds", "backfill-2026-bk", "boatrace-live",
        "three-model-replay-20261204", "venue-v4-research-20261206",
        "popularity-rank-research-20261206", "popularity-movement-research-20261206")

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="boatrace_master.sqlite")
    p.add_argument("--remote", default="origin")
    p.add_argument("--refs", nargs="+", default=REFS)
    a = p.parse_args()
    db = connect(a.db)
    try:
        for ref in a.refs:
            git("fetch", "--no-tags", a.remote, "refs/heads/"+ref)
            sha = git("rev-parse", "FETCH_HEAD")
            with tempfile.TemporaryDirectory() as tmp:
                target = str(Path(tmp)/"snapshot")
                git("worktree", "add", "--detach", target, sha)
                try:
                    print(ref, sha, ingest(db,target,ref+"@"+sha))
                finally:
                    git("worktree","remove","--force",target)
        print(verify(db))
    finally:
        db.close()

if __name__ == "__main__":
    main()
