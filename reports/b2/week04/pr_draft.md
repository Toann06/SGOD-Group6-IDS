# Pull Request Draft — SGOD-P2-W04-B2

## PR Title
`feat(B2): implement memory-scalable FL partition validation and verify real B1 core-3 partitions (SGOD-P2-W04-B2)`

## Summary
- Implements a memory-scalable, vectorized packed `int64` partition validation engine (`src/federated/packed_validator.py`) capable of auditing B1's `17,558,346`-row `index.npz` and `9,777,415`-row train partitions in ~2.8–3.1s per scenario at ~647 MB peak RSS.
- Preserves full backward compatibility with mock fixtures (`results/federated/week04/mock/`) and generic JSON/CSV adapters.
- Independently validates all 3 core W04-B1 scenarios (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`), confirming `0` leakage, `0` overlap, `0` duplicates, `100%` train coverage, and `15/15` SHA-256 checksum matches.

## Scope & Implementation Changes
- `src/federated/packed_validator.py`: Vectorized `PackedIndex` + `validate_b1_packed_scenario` (`PV01`–`PV21`), SHA-256 checksum verification (`PV20`), independent B1 fingerprint/membership hash/stats reconciliation (`PV21`), and Windows 64-bit peak RSS telemetry.
- `src/federated/cli.py`: Routes `--mode real --b1-scenario-dir` to the packed engine, adds `--expected-dataset-hash` and `--no-require-checksums`, prevents overwriting `mock` outputs.
- `src/federated/contracts.py`: Hardens `DataAdapter` with `allow_pickle=False`, strict `int64` 1-D dtype checks, and equal-length array checks.
- `src/federated/client_distribution.py`: Uses `extrasaction="ignore"` in `csv.DictWriter` for forward-compatible client metadata.
- `tests/federated/test_packed_validator.py`: Added comprehensive unit, edge-case, equivalence, CLI exit-code, and 200k-row scalability tests.

## Test & Real Data Results
- **Tests:** `47/47` federated tests PASS (`2.43s`); `244/244` full B2 regression tests PASS (`7.55s` on `origin/main` `0e452c7`); `py_compile` & `pip check` PASS.
- **A1 Contract (`91b85d2`, `v1.0.2`):** Audited read-only; compatible (`reports/b2/week04/a1_contract_compatibility_audit.md`).
- **Real Data (`K=5`, `seed=42`, `9,777,415` train rows):**
  - `iid_K5_seed42`: `PASS` (exit `0`, `3.07s`, `646.73 MB`, `mean_tv=1e-06`)
  - `label_K5_a0.5_nsiid_seed42`: `PASS` (exit `0`, `2.83s`, `646.94 MB`, `mean_tv=0.08631`)
  - `time_K5_seed42`: `PASS` (exit `0`, `2.76s`, `646.77 MB`, `mean_tv=0.00765`)
- **Reproducibility:** Deterministic CSV and audit JSON outputs match 100% across re-runs.

## Artifacts & Reproduction
- Artifacts: `results/federated/week04/real/real_scenarios_summary.md`, `docs/federated/README_W04_B2.md`, `reports/b2/week04/`.
- Reproduce: see `docs/federated/README_W04_B2.md` §4.

## Limitations & Pending Decisions
- Only 3 core scenarios from `B1_for_B2_clients_core3.zip` were available locally; remaining 5 B1 scenarios remain `NOT_VERIFIABLE` locally.
- A1 contract (`91b85d2`, draft `v1.0.2`): compatibility audit `COMPLETED` (compatible), branch `UNMERGED`, formal approval `PENDING_CONFIRMATION`.
- `DEC-002`, `DEC-003`, `DEC-004` (`K=5`), `DEC-008`, and `source_line` (`0-based` B1/B2 vs `1-based` C1/C2) remain `PENDING_CONFIRMATION`.
- Upstream `main` loader/smoke tests (`tests/test_w3_loader.py`, `tests/smoke_test.py`) have environment limitations in the shared B2 `.venv` (`torch`/`matplotlib`/`requests`/`yaml` absent).

## Reviewer Checklist
- [ ] Verify no `.npy`, `.npz`, `.zip`, or raw HCRL data is included in the diff.
- [ ] Confirm `PV01`–`PV21` results and B1 hash/stats reconciliation in `results/federated/week04/real/real_scenarios_summary.md`.
- [ ] Confirm `47/47` federated tests and `244/244` B2 regression tests pass locally (on `origin/main` `0e452c7`).
