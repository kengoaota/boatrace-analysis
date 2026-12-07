# Unified research migration

Start with the release manifest and summary. A successful research build publishes
a versioned prerelease with the compressed database, checksums, ledger reconciliation
and paired replay reports. Verify SHA256SUMS before decompressing. To select a prior
generation, restore its verified release in a separate directory. Existing source
branches and production collection remain authoritative until cutover is approved.

For a clean build, fetch remote heads with the refspec in unified-research.yml and run
`python main.py build`. For reproducibility supply `--manifest` with the saved manifest.
Run `python main.py verify` on a restored database. Backtest and learning commands take
the same database and manifest. The local writer uses an exclusive lock. Each archive
snapshot and each normalized source commits atomically. A failed generation must not
be published. The existing learning monitor owns rule selection and prospective output.
The unified audit regenerates frozen plans at their original input commits.

## Current research generation

M1 is the original 24-venue v0.2 archive. Both studies reproduce their own
trio ledgers. A includes multiple tickets and B retains its original settlement-only
rows. `native-replay --model M1 M2 M3 M4 M5` delegates to the original engines;
the shared M2/M3/M5 annual engine runs once. Inputs and completed native replays
are stored in SQLite. The first validation needs the public odds checkout pinned
in the workflow. Subsequent runs can use the pairs already preserved in SQLite.

`compare` intersects available race keys across the selected models. Its primary
scores preserve each model's stake. A separate virtual comparison divides 100 yen
among the selected tickets on each purchased race. Models retain their historical
observation windows. M1/M4 have no verified native ordered prediction in these
studies. Preserve market-order reference experiments under their actual identities.

Read unified-reports/handoff.json first. latest.json records the verified release,
input counts, cohort sizes, and unresolved learning issues. Restore a previous
release in a fresh directory using SHA256SUMS for rollback. Production scheduling
requires an approved default-branch caller to invoke the pinned reusable workflow.
Monitor its first actual scheduled release before retiring any old task. The unified
release does not place bets or publish unvalidated models into production.

The original three-model Ubuntu 24.04 run used CPython 3.12. Run 47720570649
identified a historical row mismatch with a different runtime. Run 47743151175
matched all 52,620 archived rows with the original runtime, froze 4,348 external
paired observations, and checked 546 ordered references. Use the frozen pairs
and the cached verification receipt for subsequent generations. M1 study A
and B have separate coverage reports; select B with --legacy-study B.
Source loss, input version conflicts or changed outcomes must block promotion.
