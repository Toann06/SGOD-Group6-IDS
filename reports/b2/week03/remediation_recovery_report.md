# Remediation Recovery Matrix — SGOD-P1-W03-B2

**Session ID:** SESSION-008  
**Recovered at:** 2026-11-30T23:35:00+07:00  
**Branch:** `feature/P1-W3-B2-data-verification`  
**HEAD:** `8475375d0407401517f232e1209a2ba13bf452d7`  
**Local main:** `c01f3fead0373abebd1d898bba9d67616240702d`  
**Interruption reason:** Previous session (SESSION-007) interrupted after editing `leakage_audit.py` L06 contiguous purge gap logic; `test_w03_b2_leakage_audit.py` had 1 failure prior to the final L06 fix, and just passed 13/13 after the fix.

---

## Recovery Matrix (REM-001 to REM-007 + Final Testing)

| Remediation ID | Existing implementation | Test evidence | Current status | Remaining work | Exact next action |
|---|---|---|---|---|---|
| **REM-001** (Normalization real-data verification) | `results/preprocessing/week03/run_normalization_audit.py`, `src/preprocessing/tools/normalization_audit.py`, `results/preprocessing/week03/normalization_audit.json` (N01-N04, N06 PASS; N05 PROVISIONAL on 20k DoS) | `test_w03_b2_normalization.py` (check current pass + negative/perturbation tests) | `PARTIALLY_IMPLEMENTED` | Verify val/test perturbation negative test & feature-order test coverage in `test_w03_b2_normalization.py` | Run `pytest tests/preprocessing/test_w03_b2_normalization.py` and add missing negative test if needed |
| **REM-002** (Leakage verification) | `src/preprocessing/tools/leakage_audit.py` (L04, L06, L07, L09 fixed; L06 contiguous purge gap just fixed) | `test_w03_b2_leakage_audit.py`: **13/13 PASS** (just verified). `leakage_audit.json` predates latest L06 edit | `PARTIALLY_IMPLEMENTED` | Regenerate `leakage_audit.json` with latest code; verify L08 with IAT or document L08->N01 linkage; add negative tests for L04/L06 if missing | Re-run `leakage_audit` CLI, check negative tests in `test_w03_b2_leakage_audit.py` |
| **REM-003** (Split reproducibility) | `src/preprocessing/tools/split_manifest.py` (`flag_raw`->`label`, `SGOD_DATA_DIR`), `results/preprocessing/week03/split_manifest.json` (`reproducible=True`, `attack`/`normal` populated) | `test_w03_b2_split_manifest.py` (check current pass) | `PARTIALLY_IMPLEMENTED` | Verify `SAMPLE_ONLY` vs `FULL_DATASET` scope flag & multi-source/normal TXT check if supported | Check `split_manifest.json` fields & run `test_w03_b2_split_manifest.py` |
| **REM-004** (Dataset versioning & provenance) | `src/preprocessing/tools/dataset_manifest.py` (`implementation_fingerprint` added), `results/preprocessing/week03/dataset_manifest.json` (`identity_hash` preserved) | `test_w03_b2_dataset_manifest.py` (needs fingerprint stability test) | `PARTIALLY_IMPLEMENTED` | Add test for `implementation_fingerprint` determinism & no timestamp/abs-path leakage | Add fingerprint test to `test_w03_b2_dataset_manifest.py` and run |
| **REM-005** (IDS-ready contract) | `results/preprocessing/week03/create_provisional_ids_sample.py`, `results/preprocessing/week03/provisional_ids_sample/` (`X_a`, `X_b`, `y`, `NOT_READY_FOR_TRAINING.txt`, `provisional_meta.json`) | `test_w03_b2_ids_contract.py`: 16/16 PASS | `COMPLETED_VERIFIED` | None (provisional sample & blockers documented; full release blocked by DEC-002/008/DEC-W03-04/BLK-001) | Reuse existing evidence |
| **REM-006** (Real-data coverage) | `results/preprocessing/week03/run_leakage_audit_multisource.py`, `leakage_audit_multisource.json` (40k across 4 CSVs) | Executed on DoS, Fuzzy, gear, RPM (10k each) | `PARTIALLY_IMPLEMENTED` | Re-run after L06 edit; verify shared-tail region explicitly + check `normal_run_data.txt` coverage & document resource/streaming scope | Extend/re-run multi-source + shared-tail verification |
| **REM-007** (Documentation & evidence consistency) | `README_W03_B2.md`, `CHECKPOINT.json`, `PROGRESS.md`, `SESSION_LOG.md`, `NEXT_ACTION.md`, `BLOCKERS.md` (stale from SESSION-004/005) | `pytest --collect-only` shows 157 baseline tests | `NOT_STARTED` | Sync all docs with actual pytest count; update `README_W03_B2.md` with `SGOD_DATA_DIR`; write `final_quality_audit.md`, `final_test_report.md`, `integration_handoff.md` | Execute after REM-001..006 and final testing |
| **Final Testing & Quality Gates** | `test_results_session7.txt` had 156/157 (1 fail on L06, now fixed) | Pending full re-run | `NOT_STARTED` | Run full `pytest tests/preprocessing -v`, syntax/import check, `pip check`, JSON validity, manifest consistency, git safety | Run after all code/test edits complete |
