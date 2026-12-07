#!/usr/bin/env bash
set -euo pipefail
# Each run starts on a fresh runner. Restore the last published verified generation.
# Keep the historical generation assets immutable; only replace a new temporary file.
test ! -e boatrace_master.sqlite
tags=$(gh api "repos/$GITHUB_REPOSITORY/releases?per_page=100" --jq '.[] | select(.draft == false) | .tag_name | select(startswith("unified-db-"))')
seed=unified-db-47718454601-1
for tag in $( { echo "$tags"; echo "$seed"; } | awk 'NF && !seen[$0]++' ); do
  [[ "$tag" =~ ^unified-db-[0-9]+-[0-9]+$ ]] || continue
  out=$(mktemp -d)
  if gh release download "$tag" --dir "$out" -p SHA256SUMS -p boatrace_master.sqlite.zst &&
     (cd "$out" && awk '$2=="boatrace_master.sqlite.zst"{print;found=1}END{exit !found}' SHA256SUMS | sha256sum -c -) &&
     zstd -dq "$out/boatrace_master.sqlite.zst" -o "$out/master" &&
     python - "$out/master" <<'PY'
import sqlite3,sys
with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True) as db:
    if db.execute("PRAGMA quick_check").fetchone()!=("ok",):
        raise ValueError("invalid checkpoint")
PY
  then
    mv "$out/master" boatrace_master.sqlite
    echo "RESTORED_TAG=$tag" >> "$GITHUB_ENV"
    rm -r "$out"
    exit 0
  fi
  echo "::warning::Could not restore $tag; trying previous published generation"
  rm -r "$out"
done
exit 1
