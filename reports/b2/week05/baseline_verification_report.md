# Baseline Verification Report — SGOD-P2-W05-B2 (Phase 1B)

**Date:** 2026-12-10
**Branch:** `feature/P2-W5-B2-local-dataloader` (`e798359e63363270f9698e6fd7ecae1595a3d143`)
**Environment:** `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe` (Python `3.10.11`, `torch==2.6.0+cpu`)

---

## 1. B2 Regression Baseline Comparison

| Suite | Phase 1A (`.venv`) | Phase 1B (`.venv-w05`) | Exit Code | Status |
|---|---|---|---|---|
| `tests/federated` | 47 passed (3.17s) | **47 passed** (3.29s) | `0` | **PASS** |
| `tests/federated tests/preprocessing tests/unit/data_validation` | 244 passed (7.32s) | **244 passed** (11.74s) | `0` | **PASS** |

*Note: `244` includes the `47` federated tests; counts are never summed.*

---

## 2. Upstream Test Suites Classification

| Suite | Passed | Failed | Skipped | Collection Errors | Elapsed | Exit Code | Classification | Root Cause / Notes |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `tests/test_w3_loader.py` | 53 | 0 | 2 | 0 | 18.14s | `0` | **PASS** (53) + **SKIPPED** (2) | Skips require `SGOD_HCRL_RAW` (`BLOCKED_BY_MISSING_DATA`) and `SGOD_CNN_FILE` (`BLOCKED_BY_DEPENDENCY`). |
| `tests/test_w4_c1.py` | 111 | 0 | 1 | 0 | 15.54s | `0` | **PASS** (111) + **SKIPPED** (1) | Skip requires `SGOD_HCRL_RAW` (`BLOCKED_BY_MISSING_DATA`). |
| `tests/w04_a4` | 30 | 0 | 0 | 0 | 3.84s | `0` | **PASS** | All 30 A4 guardrail tests pass. |
| `tests/test_fl_server.py` | 0 | 0 | 0 | 1 | 3.78s | `2` | **BLOCKED_BY_DEPENDENCY** | Imports `models.w04_a2` which uses Python 3.11+ `datetime.UTC`. |
| `tests/w04_a2` | 0 | 0 | 0 | 1 | 3.76s | `2` | **BLOCKED_BY_DEPENDENCY** | `models/w04_a2/mlp_baseline.py:23` uses `from datetime import UTC, datetime` (requires Python `>=3.11`, `.venv-w05` is `3.10.11`). |
| `tests/w04_a3` | 0 | 0 | 0 | 1 | 0.58s | `2` | **BLOCKED_BY_DEPENDENCY** | `training/w04_a3/eval_cfg0_vs_cfga.py:9` uses `from datetime import UTC, datetime` (requires Python `>=3.11`). |

---

## 3. Root-Cause Separation (B2 vs. Upstream)

- **B2-owned code:** `244/244` tests PASS on Python `3.10.11` with `.venv-w05`.
- **Upstream Python 3.11+ `datetime.UTC` dependency:** `models/w04_a2/mlp_baseline.py:23`, `training/w04_a2/train_mlp_baseline.py:25`, and `training/w04_a3/eval_cfg0_vs_cfga.py:9` use `datetime.UTC` (introduced in Python 3.11). This blocks collection of `tests/w04_a2`, `tests/w04_a3`, and `tests/test_fl_server.py` under Python `3.10.11`. Upstream files were left unmodified per Phase 1B policy.
- **Note for Phase 2 / Integration:** When testing B2 dataloaders against A2 `MLPBaseline`, either A2's `datetime.UTC` should be patched upstream to `timezone.utc` (matching `src/fl/contracts.py:18`) or A-team/C4 should confirm Python 3.11+ as the shared runtime.
