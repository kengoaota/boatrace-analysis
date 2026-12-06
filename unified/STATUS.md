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

## Open acceptance items

* Locate authenticated evidence for M1 v0.2. The former live display label
  `previous` identifies v0.3-E; existing ordered references keep their original names.
* Reconcile M2/M3/M5 annual flat-stake records and M3/M4 native paired replays
  separately; exposure, cutoffs, input coverage and stake bases differ.
* Complete prediction parity and forward holdout evaluation for each verified model,
  durable incremental scheduled processing, and the unified notification handover.
* Keep the four existing boat automations active until their replacement has been
  observed on schedule. Default-branch changes require owner approval.
