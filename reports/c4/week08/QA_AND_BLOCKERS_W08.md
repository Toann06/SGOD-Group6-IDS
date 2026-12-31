# SGOD P3-W08-C4 — QA, Demo Runner & Blocker Report

- Branch: `feature/P2-W08-C4-demo-qa`
- Owner: C4 | Reviewer: A1

## 1. Pytest W08 Suite
- Command: `pytest tests/federated/test_w08_canonical_serialization.py tests/w08_a2 tests/w08_a3 tests/w08_b1 tests/test_w8_c1_demo.py -q`
- Result: **241 passed, 2 failed, 9 skipped**.
- Under `PYTHONIOENCODING=utf-8`, `tests/w08_b1/test_capture_fl.py`: **PASS** (1 passed, with `PytestUnhandledThreadExceptionWarning` from `subprocess.run(..., text=True)` using `cp1252` in `_readerthread`).

## 2. Consolidated Runner
- `scripts/w08_c4_demo_qa.ps1` (checks W08-A2 raw SHA256, runs W08 pytest suite, verifies B1 capture_fl under UTF-8).

## 3. Blockers & Hygiene Findings
- **Blocker 1 (Windows CRLF vs SHA256SUMS):** `tests/w08_a2/test_w08_a2_weight_impact_probe.py::test_real_w08_a2_artifacts_when_present` fails with `10/10 MISMATCH` in `results/w08_a2/SHA256SUMS.txt` under Windows `core.autocrlf=true`. `results/w08_a2/SHA256SUMS.txt` was NOT modified locally to avoid corrupting Linux/CI hashes.
- **Blocker 2 (Windows cp1252 encoding in B1):** `scripts/w08_b1_capture_fl.py` prints Vietnamese output to stdout, triggering `UnicodeEncodeError` under `cp1252` in `test_capture_then_verify_and_detect_tampering`.
