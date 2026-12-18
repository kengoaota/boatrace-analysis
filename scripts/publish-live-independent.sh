#!/usr/bin/env bash
set -euo pipefail
root="$1"
stop="$2"
last_status=0
failure_delay=8
last_published="$(git -C "$root" rev-parse HEAD)"
script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/publish_live_delta.py"
push_pending() {
  local head
  head="$(git -C "$root" rev-parse HEAD)" || return 1
  [[ "$head" != "$last_published" ]] || return 0
  # Only immutable commits are read. Never rebase or check out the running collector.
  local cmd=(timeout --kill-after=5s 85s python3 "$script" "$root" "$last_published" "$head")
  if [[ -n "${BOATRACE_GIT_LOCK:-}" ]]; then
    flock -w 15 "$BOATRACE_GIT_LOCK" "${cmd[@]}" || return 1
  else
    "${cmd[@]}" || return 1
  fi
  last_published="$head"
}
publish() {
  local final="${1:-0}" path only_status=1
  # Only the publisher stages files. No force push, reset or data deletion.
  git -C "$root" add --ignore-removal -- ':(glob)live/**/*.json' || return 1
  if ! git -C "$root" diff --cached --quiet; then
    while IFS= read -r path; do
      case "$path" in
        */collector_status.json|*/analysis_worker_status.json|*/exacta_worker_status.json|*/exhibition14_worker_status.json|*/venue_research_worker_status.json|*/settlement_worker_status.json|*/current_odds_reference/status.json) ;;
        *) only_status=0; break ;;
      esac
    done < <(git -C "$root" diff --cached --name-only)
    # Heartbeats alone need not create a remote transaction every 15 seconds.
    if (( final || ! only_status || SECONDS-last_status>=60 )); then
      git -C "$root" -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -m 'Save deadline-first observations and independent analysis' || return 1
      last_status=$SECONDS
    fi
  fi
  # Retry already committed data even if only heartbeat changes are staged.
  push_pending
}
while [ ! -f "$stop" ]; do
  if publish; then
    failure_delay=8
  else
    echo 'Publisher retry pending; local observations retained' >&2
    failure_delay=$((failure_delay*2))
    (( failure_delay<=60 )) || failure_delay=60
  fi
  sleep "$failure_delay"
done
for attempt in 1 2 3; do
  if publish 1; then exit 0; fi
  sleep $((attempt*8))
done
exit 1
