#!/usr/bin/env bash
set -euo pipefail
root="$1"
git -C "$root" add -- live/
if git -C "$root" diff --cached --quiet; then
  exit 0
fi
git -C "$root" -c user.name='github-actions[bot]' \
  -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
  commit -m 'Save BOAT RACE timed observations and predictions'
git -C "$root" push origin HEAD:refs/heads/boatrace-live
