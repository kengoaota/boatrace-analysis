"""Offline tests for earliest observations and bounded hourly retries."""
import sys
from datetime import datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_odds_policy import reference_due
jst=ZoneInfo('Asia/Tokyo')
now=datetime(2026,12,5,3,0,tzinfo=jst)
assert reference_due({},now)
missing={'status':'missing','finished_at':now.isoformat()}
assert not reference_due(missing,now+timedelta(minutes=59))
assert reference_due(missing,now+timedelta(hours=1))
assert not reference_due({'status':'saved','fetched_at':now.isoformat()},now+timedelta(hours=8))
assert reference_due({'status':'missing','requested_at':'invalid'},now)
assert not reference_due({'status':'missing','requested_at':now.isoformat()},now)
root=Path(__file__).resolve().parents[1]
workflow=(root/'.github/workflows/collect-live.yml').read_text()
watch=(root/'.github/workflows/live-watchdog.yml').read_text()
assert "cron: '0 18 * * *'" in workflow and "cron: '5 21 * * *'" in workflow
from scripts.live_session import select_mode
assert "scripts/live_session.py plan" in workflow and "scripts/live_session.py run" in workflow
assert select_mode(now, "schedule", "0 18 * * *", "") == "live"
assert select_mode(now.replace(hour=6, minute=5), "schedule", "5 21 * * *", "") == "live"
# Only the explicitly requested main-branch deployment can cancel a running collector.
# Automatic and manual collectors share a group. Validation pushes cannot evict them.
group = next(line for line in workflow.splitlines() if line.strip().startswith('group:'))
assert "github.event_name == 'push'" in group and "'boatrace-live-check' || 'boatrace-live'" in group
assert "!contains(github.event.head_commit.message, '[run-live]')" in group
assert "!contains(github.event.head_commit.message, '[calibrate-wind]')" in group
expected = "cancel-in-progress: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' && contains(github.event.head_commit.message, '[restart-live]') && contains(github.event.head_commit.message, '[run-live]') }}"
assert [line.strip() for line in workflow.splitlines() if line.strip().startswith("cancel-in-progress:")] == [expected]
assert "3<=now.hour<6" in watch
print('PASS: 03:00 start, 06:05 fallback, hourly missing-only retry and immutable successful odds')
