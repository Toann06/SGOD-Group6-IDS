# Phase 4 Cross-Scenario Summary — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Machine-Readable Evidence:** `reports/b2/week05/phase4_scenarios_summary.json`, `reports/b2/week05/phase4_resource_metrics.json`

---

## 1. Scenario Totals (Do Not Sum Across Scenarios as Unique Records)

| Scenario | Expected `n_k` Sum | Actual `n_k` Sum | Verified Labels | Mismatches | Duplicates / Overlap / Leakage | DataLoader | Disk (MiB) | Verdict |
|---|---:|---:|---:|---:|---|---|---:|---|
| `iid_K5_seed42` | 9,777,415 | 9,777,415 | 9,777,415 | 0 | 0 / 0 / 0 | PASS | 820.56 | **PASS** |
| `label_K5_a0.5_nsiid_seed42` | 9,777,415 | 9,777,415 | 9,777,415 | 0 | 0 / 0 / 0 | PASS | 820.56 | **PASS** |
| `time_K5_seed42` | 9,777,415 | 9,777,415 | 9,777,415 | 0 | 0 / 0 / 0 | PASS | 820.56 | **PASS** |

*Unavailable B1 scenarios (`label_K5_a{1.0,0.5,0.1}_seed42`, `label_K5_a{1.0,0.1}_nsiid_seed42`): explicitly **`NOT_VERIFIABLE`**.*

---

## 2. Per-Client Summary (15 Clients)

| Scenario | Client | `n_k` (Expected = Actual) | `normal` | `dos` | `fuzzy` | `gear` | `rpm` | Disk (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `iid_K5_seed42` | `iid-01` | 1,955,484 | 1,623,463 | 82,582 | 76,276 | 83,983 | 89,180 | 164.11 | **PASS** |
| `iid_K5_seed42` | `iid-02` | 1,955,482 | 1,623,462 | 82,581 | 76,276 | 83,983 | 89,180 | 164.11 | **PASS** |
| `iid_K5_seed42` | `iid-03` | 1,955,481 | 1,623,462 | 82,581 | 76,275 | 83,983 | 89,180 | 164.11 | **PASS** |
| `iid_K5_seed42` | `iid-04` | 1,955,484 | 1,623,462 | 82,582 | 76,276 | 83,983 | 89,181 | 164.11 | **PASS** |
| `iid_K5_seed42` | `iid-05` | 1,955,484 | 1,623,462 | 82,582 | 76,276 | 83,983 | 89,181 | 164.11 | **PASS** |
| `label_K5_a0.5_nsiid_seed42` | `label-01` | 2,325,412 | 1,623,463 | 164,599 | 126,342 | 272,160 | 138,848 | 195.16 | **PASS** |
| `label_K5_a0.5_nsiid_seed42` | `label-02` | 1,964,598 | 1,623,462 | 1,278 | 176,506 | 725 | 162,627 | 164.88 | **PASS** |
| `label_K5_a0.5_nsiid_seed42` | `label-03` | 1,782,338 | 1,623,462 | 38,893 | 9,722 | 46,524 | 63,737 | 149.58 | **PASS** |
| `label_K5_a0.5_nsiid_seed42` | `label-04` | 1,852,856 | 1,623,462 | 135,434 | 153 | 93,807 | **0** | 155.50 | **PASS** |
| `label_K5_a0.5_nsiid_seed42` | `label-05` | 1,852,211 | 1,623,462 | 72,704 | 68,656 | 6,699 | 80,690 | 155.45 | **PASS** |
| `time_K5_seed42` | `time-01` | 1,955,483 | 1,622,688 | 81,750 | 85,701 | 73,273 | 92,071 | 164.11 | **PASS** |
| `time_K5_seed42` | `time-02` | 1,955,482 | 1,613,394 | 84,499 | 78,036 | 86,503 | 93,050 | 164.11 | **PASS** |
| `time_K5_seed42` | `time-03` | 1,955,483 | 1,638,197 | 80,431 | 57,094 | 88,101 | 91,660 | 164.11 | **PASS** |
| `time_K5_seed42` | `time-04` | 1,955,484 | 1,634,729 | 79,917 | 72,257 | 86,162 | 82,419 | 164.11 | **PASS** |
| `time_K5_seed42` | `time-05` | 1,955,483 | 1,608,303 | 86,311 | 88,291 | 85,876 | 86,702 | 164.11 | **PASS** |
