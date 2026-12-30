# SGOD P2-W07-C4 — QA, Demo Runner & Blocker Report

- Branch: `feature/P2-W07-C4-demo-qa-fixes`
- Owner: C4 | Reviewer: A1 | REQ: REQ-06

## 1. Demo & Benchmark Verification
- `scripts/w07_a4/demo_risk_guard.py`: PASS (`all_failure_probes_rejected: true`, status `DEMO_RELEASE_CANDIDATE_PENDING_MENTOR`).
- `scripts/w07_c2_fl_benchmark.py --warmup 1 --iterations 2`: PASS (tracked files in `outputs/w07_c2_benchmark/` restored after run to avoid unintended artifact churn).
- `scripts/w07_b3/run_w07_b3_demo_export.py --skip-train` against `outputs/w07_b3/summary`: FAIL (`FileNotFoundError` for `iid_K5_seed42_s42/round_metrics.csv` — `w06_summarize_fl.py` expects raw run subdirs, not exported summary).
- Consolidated runner: `scripts/w07_c4_demo_qa.ps1`.

## 2. Pytest W07 Suite
- Command: `pytest tests/w07_a2 tests/w07_a3 tests/w07_a4 tests/w07_b3 tests/test_w7_c1_serialization_bytes.py -q`
- Result: **115 passed, 1 failed**.

## 3. Blockers & Hygiene Findings
- **Blocker (Windows CRLF vs SHA256SUMS):** `tests/w07_a2/test_w07_a2_demo_release.py::test_w07_a2_exported_artifacts_and_sha256sums` fails with `11/11 MISMATCH`. All 11 referenced files are checked out as `CRLF` under Windows `core.autocrlf=true`, while `.gitattributes` does not enforce `eol=lf` for W07 paths. **Intentional non-fix:** `results/w07_a2/SHA256SUMS.txt` was NOT modified locally to avoid corrupting Linux/CI hashes.
- **Carry-over hygiene:** `tests/w06_a4/test_w06_a4_fp_fn_bias.py` remains 1 CRLF failure (38/39 pass), outside C4 W07 scope.
