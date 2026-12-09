# Partition Validation Report — SGOD-P2-W04-B2

**Date:** 2026-12-09<br>
**Dataset:** HCRL Car-Hacking (`v1`, `schema=v1`, `dataset_identity_hash=4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b`)<br>
**Index:** `17,558,346` total rows (`9,777,415` train, `1,912,480` val, `2,027,224` test, `276,955` purged, `3,564,272` excluded_shared_tail)

## 1. Real Data Validation Results (3 Core B1 Scenarios)

| Scenario | Clients | Train Rows | Assigned | Unique | Intra-Dup | Cross-Overlap | Val/Test/Purged/Excl Leak | Unknown | Missing Train | Mean TV | Status | Exit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `iid_K5_seed42` | 5 | 9,777,415 | 9,777,415 | 9,777,415 | 0 | 0 | 0/0/0/0 | 0 | 0 | 1e-06 | `PASS` | 0 |
| `label_K5_a0.5_nsiid_seed42` | 5 | 9,777,415 | 9,777,415 | 9,777,415 | 0 | 0 | 0/0/0/0 | 0 | 0 | 0.08631 | `PASS` | 0 |
| `time_K5_seed42` | 5 | 9,777,415 | 9,777,415 | 9,777,415 | 0 | 0 | 0/0/0/0 | 0 | 0 | 0.00765 | `PASS` | 0 |

## 2. Mock Baseline
- `mock_seeded_stratified` (`seed=42`, 4 clients, 120 rows): `PASS` (exit code `0`), artifacts preserved under `results/federated/week04/mock/`.
