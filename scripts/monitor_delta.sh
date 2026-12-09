#!/usr/bin/env bash
# Shared monitor guard. Caller owns the output branch; no force-push.
delta_ready() {
  local current="$1" last_ok="$2" last_failed="$3" retry_after="$4"
  [[ "$current" != "$last_ok" ]] || return 1
  [[ "$current" != "$last_failed" || "$SECONDS" -ge "$retry_after" ]]
}
delta_publish() {
  local out="$1" branch="$2" message="$3"
  git -C "$out" add . || return 1
  if ! git -C "$out" diff --cached --quiet; then
    git -C "$out" commit -m "$message" || return 1
  fi
  local head published
  head="$(git -C "$out" rev-parse --verify HEAD 2>/dev/null)" || return 0
  published="$(git -C "$out" rev-parse --verify "refs/remotes/origin/$branch" 2>/dev/null || true)"
  if [[ "$head" == "$published" || "$head" == "${DELTA_LAST_PUBLISHED:-}" ]]; then return 0; fi
  git -C "$out" push origin "HEAD:refs/heads/$branch" || return 1
  DELTA_LAST_PUBLISHED="$head"
}
delta_reset_if_changed() {
  local dir="$1"
  local head incoming
  head="$(git -C "$dir" rev-parse HEAD)" || return 1
  incoming="$(git -C "$dir" rev-parse FETCH_HEAD)" || return 1
  [[ "$head" == "$incoming" ]] || git -C "$dir" reset --hard "$incoming"
}
