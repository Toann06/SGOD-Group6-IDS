# Final Test Report — SGOD-P1-W03-B2

**Date:** 2026-12-01T00:32:53+07:00 (SESSION-009)  
**Python:** `D:\SGOD\SGOD-B2\.venv\Scripts\python.exe` (Python 3.10.11, pytest 9.2.0)  
**Environment:** `SGOD_DATA_DIR=D:\SGOD\SGOD-B2`  
**Evidence Log:** `reports/b2/week03/test_results_session9.txt`

---

## 1. Execution Summary

- **Command:** `D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m pytest tests\preprocessing -v --tb=short`
- **Exit Code:** `0`
- **Runtime:** `3.86s`
- **Collected / Passed / Failed / Skipped:** `162 / 162 / 0 / 0`
- **pip check:** `No broken requirements found.` (ExitCode=0)

---

## 2. Exact Per-File Test Breakdown (`pytest --collect-only -q`)

| Test File | Scope | Count | Status |
|---|---|---|---|
| `tests/preprocessing/test_b1_gap.py` | W02 B1 gap regression | 5 | ✅ 5/5 PASS |
| `tests/preprocessing/test_regression_and_fixes.py` | W02 regression & fixes | 17 | ✅ 17/17 PASS |
| `tests/preprocessing/test_w02_b2.py` | W02 preprocessing core | 49 | ✅ 49/49 PASS |
| `tests/preprocessing/test_w03_b2_dataset_manifest.py` | F3 manifest + `implementation_fingerprint` | 25 | ✅ 25/25 PASS |
| `tests/preprocessing/test_w03_b2_ids_contract.py` | F5 IDS contract (`float32`/`int64`, 23/22) | 16 | ✅ 16/16 PASS |
| `tests/preprocessing/test_w03_b2_leakage_audit.py` | F1 leakage + negative tests (L01/03/04/06/09) | 15 | ✅ 15/15 PASS |
| `tests/preprocessing/test_w03_b2_normalization.py` | F4 IAT scaler train-only + perturbation | 16 | ✅ 16/16 PASS |
| `tests/preprocessing/test_w03_b2_split_manifest.py` | F2 split reproducibility, variable-DLC & label accounting | 19 | ✅ 19/19 PASS |
| **TOTAL** | **71 W02 + 91 W03** | **162** | **✅ 162/162 PASS** |

---

## 3. CLI & Real-Data Audit Runs (All ExitCode=0)

| Script / Module | Sample Scope | Output Artifact | Result |
|---|---|---|---|
| `src.preprocessing.tools.dataset_manifest` | 5/5 raw files (901.52 MB) | `results/preprocessing/week03/dataset_manifest.json` | `B1 reference match: True`, `identity_hash` + `implementation_fingerprint` |
| `src.preprocessing.tools.split_manifest` | 50k `DoS_dataset.csv` | `results/preprocessing/week03/split_manifest.json` | `Reproducible: True`, `attack`/`normal` counts populated |
| `src.preprocessing.tools.leakage_audit` | 50k `DoS_dataset.csv` | `results/preprocessing/week03/leakage_audit.json` | `PASS_PARTIAL` (L01/03/04/05/06/07/09 PASS, 0 FAIL) |
| `results/preprocessing/week03/run_leakage_audit_multisource.py` | 55k across all 5 files + shared-tail | `results/preprocessing/week03/leakage_audit_multisource.json` | `PASS_PARTIAL`, `excluded_shared_tail=5000`, 0 FAIL |
| `results/preprocessing/week03/run_normalization_audit.py` | 20k `DoS_dataset.csv` (real IAT) | `results/preprocessing/week03/normalization_audit.json` | `PASS_PARTIAL` (N01/02/03/04/06 PASS, N05 PROVISIONAL) |
| `results/preprocessing/week03/create_provisional_ids_sample.py` | 5k `DoS_dataset.csv` (train) | `results/preprocessing/week03/provisional_ids_sample/` | `X_a=(3551,23) float32`, `X_b=(3551,22) float32`, `y=(3551,) int64` (`NOT_READY_FOR_TRAINING`) |
