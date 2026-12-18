# Final Test Report — SGOD-P2-W04-B2

**Date:** 2026-12-10<br>
**HEAD:** `0e452c7b570f95a47d68d4c3c4bdb0cba43b468c` (after `git merge --ff-only origin/main`)<br>
**Python:** `D:\SGOD\SGOD-B2\.venv\Scripts\python.exe` (`3.10.11`, 64-bit, `numpy 2.2.6`, `pytest 9.2.0`)

## 1. Current Test Results (Post-`origin/main` Integration)

| Suite | Passed | Failed | Skipped | Exit Code | Duration |
|---|---:|---:|---:|---:|---:|
| **W04-B2 Federated Suite (`tests/federated/`)** | 47 | 0 | 0 | 0 | 2.43s |
| **Full B2 Regression (`tests/federated tests/preprocessing tests/unit/data_validation`)** | 244 | 0 | 0 | 0 | 7.55s |
| **`python -m pip check`** | — | — | — | 0 | — |

## 2. Upstream Main Loader & Smoke Tests (Environment-Gated)
- `tests/test_w3_loader.py`: Collection error (`ModuleNotFoundError: No module named 'torch'`) — `torch` is not installed in shared B2 `.venv` (upstream dependency outside W04-B2 scope).
- `tests/w03_b3/test_review_tensor_dataloader.py` + `tests/smoke_test.py`: `6 passed`, `4 failed` (`test_02_core_packages_importable` for `torch`, `matplotlib`, `requests`, `yaml` absent from shared B2 `.venv`).

## 3. Historical Test Checkpoints (Pre-`origin/main` Merge)
- **Baseline (2026-12-06, on `e2c1f24`):** `226 passed` (`8.49s`).
- **Post-IQA-01..03 (2026-12-09, on `e2c1f24`):** `238 passed` (`45` federated + `193` regression, `3.82s`–`4.01s`).
- **Post-REV-01/REV-02 (2026-12-09, on `e2c1f24`):** `240 passed` (`47` federated + `193` regression, `6.87s`).
- **Post-`origin/main` (`0e452c7`):** `244 passed` (`47` federated + `197` preprocessing/data_validation, `7.55s`).
- Mock CSV SHA-256 (`results/federated/week04/mock/client_distribution.csv`): `1580ecb448a929c92efb1ed229915e143c09091a152d77557771be2288d5eecf` (unchanged).
