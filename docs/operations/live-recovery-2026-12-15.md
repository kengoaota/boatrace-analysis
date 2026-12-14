# Live collection recovery — 2026-12-15 JST

At 08:36 JST, current-day schedule and prediction files were absent. Collector and watchdog workflow definitions were active; no collector start was visible in the overnight run list. The previous day's persisted transport cooldown was expired. Rechecked run statuses: no active or queued work visible; an inconsistent pending count cleared on recheck.

Request one start of the current main collector using its existing `[run-live]` push trigger. No `[restart-live]` flag: do not interrupt an active collector. Existing concurrency, transport cooldown, timestamp validation and publication rules remain unchanged. Do not backfill missed pre-deadline snapshots with current observations. No changes to prediction logic or historical data. Verify new run and saved schedule before reporting recovery complete.
