#!/usr/bin/env bash
set -euo pipefail
root="$1"
stop="$2"
# Only the publisher uses the Git index. Atomic JSON renames prevent partial reads;
# .tmp files are never staged. No force-push and no reset on failure.
publish() {
  git -C "$root" add -- ':(glob)live/**/*.json' || return $?
  if git -C "$root" diff --cached --quiet; then
    # Retry any previously committed, unpushed data.
    if [ "$(git -C "$root" rev-parse HEAD)" != "$(git -C "$root" rev-parse origin/boatrace-live)" ]; then
      timeout --kill-after=5s 30s git -C "$root" push origin HEAD:refs/heads/boatrace-live || return $?
    fi
    return
  fi
  git -C "$root" -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -m 'Save deadline-first observations and independent analysis' || return $?
  timeout --kill-after=5s 30s git -C "$root" push origin HEAD:refs/heads/boatrace-live
}
while [ ! -f "$stop" ]; do
  publish || echo 'Publisher retry pending; local observations retained' >&2
  sleep 8
done
for attempt in 1 2 3; do
  if publish; then exit 0; fi
  sleep 4
done
exit 1
