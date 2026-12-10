# Final Test Report — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Branch:** `feature/P2-W5-B2-local-dataloader` (`e798359e63363270f9698e6fd7ecae1595a3d143`)
**Python Environment:** `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe` (`Python 3.10.11`, `torch==2.6.0+cpu`, `pytest==9.2.0`)

---

## 1. B2 Owned & Regression Suites (Final Run)

| Suite | Command | Passed | Failed | Skipped | Exit Code | Runtime | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **Phase 2 Materializer & Alignment** | `python -B -m pytest -p no:cacheprovider tests/federated/test_client_materializer_and_alignment.py -v` | 10 | 0 | 0 | `0` | 2.71s | **PASS** |
| **Phase 3 Local DataLoader** | `python -B -m pytest -p no:cacheprovider tests/federated/test_local_dataloader.py -v` | 6 | 0 | 0 | `0` | 7.62s | **PASS** |
| **Combined B2 Final Regression** | `python -B -m pytest -p no:cacheprovider tests/federated tests/preprocessing tests/unit/data_validation -q` | **260** | **0** | **0** | **`0`** | **14.94s** | **PASS** |

*Note: `260` = `47` W04 federated + `16` W05-B2 (`10 + 6`) + `197` W02/W03 preprocessing & data validation.*

---

## 2. Upstream Suites (Baseline Reference from Phase 1B, Outside B2 Scope)

- `tests/test_w3_loader.py`: `53 passed, 2 skipped` (`exit=0`, env-gated `SGOD_HCRL_RAW`, `SGOD_CNN_FILE`).
- `tests/test_w4_c1.py`: `111 passed, 1 skipped` (`exit=0`, env-gated `SGOD_HCRL_RAW`).
- `tests/w04_a4`: `30 passed` (`exit=0`).
- `tests/w04_a2`, `tests/w04_a3`, `tests/test_fl_server.py`: `BLOCKED_BY_DEPENDENCY` (`exit=2`, upstream A2/A3 `datetime.UTC` requires Python `>= 3.11`).
