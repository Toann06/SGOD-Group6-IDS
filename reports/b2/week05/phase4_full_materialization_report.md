# Phase 4 Full-Scale Materialization Report — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Output Directory (Outside Git):** `D:\SGOD\SGOD-B2\outputs\week05\full\`
**Module:** `src/federated/client_materializer.py` (`materialize_b1_scenario`)

---

## 1. Sequential Execution Summary

| # | Scenario | Clients | Materialized Rows | Runtime (s) | Peak RSS (MB) | Disk (MiB) | Status |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `iid_K5_seed42` | 5 | 9,777,415 | 271.794 | 1614.47 | 820.56 | **PASS** |
| 2 | `label_K5_a0.5_nsiid_seed42` | 5 | 9,777,415 | 247.023 | 1713.33 | 820.56 | **PASS** |
| 3 | `time_K5_seed42` | 5 | 9,777,415 | 267.981 | 1600.00 | 820.56 | **PASS** |

- **Total Disk Used (3 scenarios):** `2,461.68 MiB` (`2.40 GiB`).
- **Free Disk Remaining on `D:\`:** `57.18 GB`.
- **Feature Duplication:** `0` (`X.npy` stored once per client; `binary` derived via `y != 0`).
- **Remaining 5 B1 Scenarios:** `NOT_VERIFIABLE` (not delivered locally).
