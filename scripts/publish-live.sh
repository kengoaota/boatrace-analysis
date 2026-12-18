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

# Parallel collectors can update boatrace-live while this job is running.
# Rebase the local commit onto the latest remote head, then retry the push.
for attempt in 1 2 3 4 5; do
  if git -C "$root" fetch --no-tags origin boatrace-live && \
     git -C "$root" rebase origin/boatrace-live && \
     git -C "$root" push origin HEAD:refs/heads/boatrace-live; then
    exit 0
  fi
  git -C "$root" rebase --abort 2>/dev/null || true
  sleep $((attempt * 2))
done
echo "publish-live: failed to push after conflict retries" >&2
exit 1
