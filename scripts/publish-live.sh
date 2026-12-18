#!/usr/bin/env bash
set -euo pipefail
root="$1"
target_branch="${PUBLISH_BRANCH:-boatrace-live}"
git -C "$root" add -- live/
if git -C "$root" diff --cached --quiet; then
  exit 0
fi
git -C "$root" -c user.name='github-actions[bot]' \
  -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
  commit -m 'Save BOAT RACE timed observations and predictions'

# Merge the latest target branch before publishing. On first use of an
# isolated staging branch, seed it from boatrace-live.
for attempt in 1 2 3 4 5; do
  base_ref="origin/$target_branch"
  if ! git -C "$root" fetch --no-tags origin "$target_branch"; then
    git -C "$root" fetch --no-tags origin boatrace-live
    base_ref="origin/boatrace-live"
  fi
  if git -C "$root" \
       -c user.name='github-actions[bot]' \
       -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
       -c merge.renormalize=true \
       rebase -X theirs "$base_ref" && \
     git -C "$root" push origin "HEAD:refs/heads/$target_branch"; then
    if [ "$target_branch" != "boatrace-live" ] && [ -n "${GH_TOKEN:-}" ]; then
      gh workflow run integrate-live.yml --repo "${GITHUB_REPOSITORY:?}" --ref main || true
    fi
    exit 0
  fi
  git -C "$root" rebase --abort 2>/dev/null || true
  sleep $((attempt * 2))
done
echo "publish-live: failed to integrate and push after 5 retries" >&2
exit 1
