"""Fetch remote heads once and import their pinned snapshots into the unified archive."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from unified.archive import connect
from unified.snapshots import import_refs,tips


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--db",default="boatrace_master.sqlite")
    parser.add_argument("--remote",default="origin")
    parser.add_argument("--refs",nargs="+")
    args=parser.parse_args()
    subprocess.run(["git","fetch","--prune","--no-tags",args.remote,
                    f"+refs/heads/*:refs/remotes/{args.remote}/*"],check=True)
    refs=tips(args.remote)
    if args.refs:
        refs={name:refs[name] for name in args.refs}
    db=connect(args.db)
    try:
        print(json.dumps(import_refs(db,refs)))
    finally:
        db.close()


if __name__=="__main__":
    main()
