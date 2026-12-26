#!/usr/bin/env bash
# Shared monitor guard. Caller owns the output branch; no force-push.
delta_ready() {
  local current="$1" last_ok="$2" last_failed="$3" retry_after="$4"
  [[ "$current" != "$last_ok" ]] || return 1
  [[ "$current" != "$last_failed" || "$SECONDS" -ge "$retry_after" ]]
}
delta_publish() {
  local out="$1" branch="$2" message="$3"
  if [[ "${DELTA_DIRTY:-0}" == 1 ]]; then
    git -C "$out" add . || return 1
    if ! git -C "$out" diff --cached --quiet; then
      git -C "$out" commit -m "$message" || return 1
    fi
    DELTA_DIRTY=0
  fi
  local head published
  head="$(git -C "$out" rev-parse --verify HEAD 2>/dev/null)" || return 0
  published="$(git -C "$out" rev-parse --verify "refs/remotes/origin/$branch" 2>/dev/null || true)"
  if [[ "$head" == "$published" || "$head" == "${DELTA_LAST_PUBLISHED:-}" ]]; then return 0; fi
  timeout --kill-after=5s 30s git -C "$out" push origin "HEAD:refs/heads/$branch" || return 1
  DELTA_LAST_PUBLISHED="$head"
  if [[ "$branch" == research-independent-live ]]; then DELTA_RESEARCH_BASE="$head"; fi
}
delta_reset_if_changed() {
  local dir="$1"
  local head incoming
  head="$(git -C "$dir" rev-parse HEAD)" || return 1
  incoming="$(git -C "$dir" rev-parse FETCH_HEAD)" || return 1
  [[ "$head" == "$incoming" ]] || git -C "$dir" reset --hard "$incoming"
}
delta_archive_if_changed() {
  local ref="$1" target="$2" sha old temp backup
  sha="$(git rev-parse --verify "$ref")" || return 1
  old="$(cat "$target/.delta-source" 2>/dev/null || true)"
  [[ "$sha" != "$old" ]] || return 0
  temp="$(mktemp -d "${target}.new.XXXXXX")" || return 1
  if ! git archive "$sha" | tar -xf - -C "$temp"; then
    rm -rf -- "$temp"
    return 1
  fi
  printf '%s\n' "$sha" > "$temp/.delta-source" || return 1
  backup="${target}.previous"
  # These are temporary runner copies, not persistent source data.
  if [[ -e "$backup" ]]; then return 1; fi
  if [[ -d "$target" ]]; then mv "$target" "$backup" || return 1; fi
  if ! mv "$temp" "$target"; then
    [[ ! -e "$backup" ]] || mv "$backup" "$target"
    return 1
  fi
  [[ ! -e "$backup" ]] || rm -rf -- "$backup"
}

# One remote advertisement per polling cycle; fetch only changed branch tips.
delta_remote_sha() {
  local tips="$1" branch="$2"
  awk -v ref="refs/heads/$branch" '$2==ref {print $1; exit}' <<<"$tips"
}
delta_sync_snapshot() {
  local dir="$1" branch="$2" tips="$3" advertised head
  advertised="$(delta_remote_sha "$tips" "$branch")"
  [[ "$advertised" =~ ^[0-9a-f]{40}$ ]] || return 1
  head="$(git -C "$dir" rev-parse HEAD)" || return 1
  [[ "$head" != "$advertised" ]] || return 0
  timeout --kill-after=5s 30s git -C "$dir" fetch --quiet --no-tags --depth=1 origin "refs/heads/$branch" || return 1
  delta_reset_if_changed "$dir"
}
delta_fetch_changed_refs() {
  local tips="$1"; shift
  local branch advertised current
  local specs=()
  for branch in "$@"; do
    advertised="$(delta_remote_sha "$tips" "$branch")"
    [[ "$advertised" =~ ^[0-9a-f]{40}$ ]] || continue
    current="$(git rev-parse --verify "refs/remotes/origin/$branch" 2>/dev/null || true)"
    [[ "$current" == "$advertised" ]] || specs+=("refs/heads/$branch:refs/remotes/origin/$branch")
  done
  (( ${#specs[@]} )) || return 0
  timeout --kill-after=5s 45s git fetch --quiet --no-tags --depth=1 origin "${specs[@]}"
}

# The all-venue priority worker can publish to the same research branch.
# Reconcile only that branch; never force-push or discard a local forecast.
delta_sync_research_output() {
  local out="$1" advertised="$2" incoming head
  [[ "$advertised" =~ ^[0-9a-f]{40}$ ]] || return 1
  [[ "$advertised" != "${DELTA_RESEARCH_BASE:-}" ]] || return 0
  [[ -z "$(git -C "$out" status --porcelain)" ]] || return 1
  timeout --kill-after=5s 45s git -C "$out" fetch --quiet --no-tags --depth=1 origin refs/heads/research-independent-live || return 1
  incoming="$(git -C "$out" rev-parse FETCH_HEAD)" || return 1
  head="$(git -C "$out" rev-parse HEAD)" || return 1
  if [[ "$head" == "${DELTA_RESEARCH_BASE:-}" ]]; then
    git -C "$out" checkout --quiet --detach "$incoming" || return 1
  else
    # Replay only local commits, favoring already-published immutable files.
    if ! git -C "$out" rebase --no-fork-point -X ours --onto "$incoming" "$DELTA_RESEARCH_BASE"; then
      git -C "$out" rebase --abort || true
      return 1
    fi
  fi
  DELTA_RESEARCH_BASE="$incoming"
  DELTA_LAST_PUBLISHED="$incoming"
}
