#!/usr/bin/env bash
# All repositories and remote operations in this test are local temporary fixtures.
set -euo pipefail
base="$(cd "$(dirname "$0")/.." && pwd)"
source "$base/scripts/monitor_delta.sh"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
git init -q --bare "$tmp/remote"
git init -q -b boatrace-live "$tmp/source"
git -C "$tmp/source" config user.name Test
git -C "$tmp/source" config user.email test@example.invalid
git -C "$tmp/source" remote add origin "$tmp/remote"
mkdir -p "$tmp/source/live/day"
printf '{"original":true}\n' > "$tmp/source/live/day/original.json"
git -C "$tmp/source" add .
git -C "$tmp/source" commit -qm fixture
git -C "$tmp/source" push -q -u origin boatrace-live
git clone -q -b boatrace-live "$tmp/remote" "$tmp/snapshot"
# Record actual fetch invocations, not network traffic or source data.
real_git="$(command -v git)"
mkdir "$tmp/bin"
cat > "$tmp/bin/git" <<'SH'
#!/usr/bin/env bash
for arg in "$@"; do
  if [[ "$arg" == fetch ]]; then printf 'fetch\n' >> "$TEST_LOG"; break; fi
done
exec "$REAL_GIT" "$@"
SH
chmod +x "$tmp/bin/git"
export PATH="$tmp/bin:$PATH" REAL_GIT="$real_git" TEST_LOG="$tmp/fetches"
: > "$TEST_LOG"
tips="$(git -C "$tmp/source" ls-remote --heads origin boatrace-live)"
delta_sync_snapshot "$tmp/snapshot" boatrace-live "$tips"
[[ ! -s "$TEST_LOG" ]]
printf '{"new":true}\n' > "$tmp/source/live/day/new.json"
git -C "$tmp/source" add .
git -C "$tmp/source" commit -qm changed
git -C "$tmp/source" push -q origin boatrace-live
tips="$(git -C "$tmp/source" ls-remote --heads origin boatrace-live)"
delta_sync_snapshot "$tmp/snapshot" boatrace-live "$tips"
delta_sync_snapshot "$tmp/snapshot" boatrace-live "$tips"
[[ "$(wc -l < "$TEST_LOG")" == 1 ]]
[[ -f "$tmp/snapshot/live/day/new.json" ]]
[[ -f "$tmp/snapshot/live/day/original.json" ]]
git -C "$tmp/source" branch state-a
git -C "$tmp/source" branch state-b
git -C "$tmp/source" push -q origin state-a state-b
tips="$(git -C "$tmp/source" ls-remote --heads origin state-a state-b)"
(
  cd "$tmp/snapshot"
  delta_fetch_changed_refs "$tips" state-a state-b
  delta_fetch_changed_refs "$tips" state-a state-b
)
[[ "$(wc -l < "$TEST_LOG")" == 2 ]]
# Final publication preserves old data and flushes even status-only changes.
printf '{"status":"finished"}\n' > "$tmp/snapshot/live/day/collector_status.json"
touch "$tmp/stop"
BOATRACE_GIT_LOCK="$tmp/publisher.lock" bash "$base/scripts/publish-live-independent.sh" "$tmp/snapshot" "$tmp/stop"
git --git-dir="$tmp/remote" show boatrace-live:live/day/original.json >/dev/null
git --git-dir="$tmp/remote" show boatrace-live:live/day/new.json >/dev/null
git --git-dir="$tmp/remote" show boatrace-live:live/day/collector_status.json >/dev/null
echo 'PASS: unchanged commits require no fetch, changed refs batched, final publication preserves existing data'
