# Phase 4 Exhaustive Label Alignment Report — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Module:** `src/federated/label_alignment.py` (`verify_client_label_alignment`)

---

## 1. Exhaustive Verification Scope

Every single materialized row across all `15` clients (`9,777,415` rows per scenario; **no sampling**) was verified against `index.npz` (`cls` & `label`), `client_*.npy`, and `partition_map.json`:

| Scenario | Verified Rows | Label Mismatches | Duplicates / Overlap | Val/Test/Purged/Excluded Leakage | Unknown / Missing | Status |
|---|---:|---:|---:|---:|---:|---|
| `iid_K5_seed42` | 9,777,415 | **0** | **0 / 0** | **0** | **0 / 0** | **PASS (5/5 clients)** |
| `label_K5_a0.5_nsiid_seed42` | 9,777,415 | **0** | **0 / 0** | **0** | **0 / 0** | **PASS (5/5 clients)** |
| `time_K5_seed42` | 9,777,415 | **0** | **0 / 0** | **0** | **0 / 0** | **PASS (5/5 clients)** |

- **Missing-class Non-IID Preservation:** `label-04` (`n_k = 1,852,856`) verified with `rpm = 0`, `fuzzy = 153`, `num_classes = 5` preserved without local label remapping.
