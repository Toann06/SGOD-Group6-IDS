# Independent Quality Audit — SGOD-P2-W04-B2

**Date:** 2026-12-09<br>
**Scope:** Code (`src/federated/`), tests (`tests/federated/`), real-data execution (`results/federated/week04/real/`), and Git scope isolation.

## 1. Findings & Resolutions

| ID | Severity | Finding | Root Cause | Resolution & Evidence |
|---|---|---|---|---|
| **IQA-01** | High | `_get_peak_rss_mb()` raised Windows fatal exception `0xc0000008` in 64-bit Python. | `ctypes.windll.kernel32.GetCurrentProcess()` truncated 64-bit `HANDLE` without explicit `restype = wt.HANDLE`. | Fixed with `ctypes.WinDLL`, `wt.HANDLE` `restype`, and `GetProcessMemoryInfo.argtypes`. Verified in `238/238 PASS`. |
| **IQA-02** | High | `export_distribution_artifacts()` raised `ValueError` on extra client dict keys (`file`, `source_distribution`, `tv_distance_to_global`, `membership_hash_sha256`). | `csv.DictWriter` defaulted to `extrasaction="raise"`. | Updated `client_distribution.py` to `extrasaction="ignore"`, preserving CSV schema & mock SHA-256. |
| **IQA-03** | Medium | `c_unknown_labels` used cumulative `unknown_labels_count` in per-client dict in `packed_validator.py`. | Shared accumulator assigned directly to client row dict. | Replaced with per-client `c_unknown_labels` and re-ran `238/238` tests + all 3 real scenarios. |

## 2. Audit Checklist
- **Correctness & Fail-Closed:** Verified `NOT_VERIFIABLE` (exit `2`) when `index.npz` is omitted, `FAIL` (exit `1`) on missing/invalid checksums, version/hash mismatches, leakage, overlap, or partial coverage.
- **Memory & Runtime:** Peak RSS **~647 MB** (out of 5.13 GB available RAM), runtime **2.76–3.07s** per 9.77M-row scenario.
- **Reproducibility:** `csv_match=True` and `partition_audit_match=True` across all 3 real scenarios.
- **Cross-Artifact Consistency:** Verified `partition_audit.json`, `leakage_audit.json`, `client_distribution.json`, `client_distribution.csv`, `execution_summary.json`, and `runtime_metrics.json` match across all 3 scenarios.
- **Git Scope Isolation:** Zero tracked files modified; `e HEAD`, `e main`, and week 3 provisional files untouched.
