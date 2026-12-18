# W04-B1 Integration Audit — SGOD-P2-W04-B2

**Last Updated:** 2026-12-09<br>
**B1 Inputs Audited:** `B1_for_B2_clients_core3.zip`, `B1_for_B2_index.zip` (`tool_version: 1.1.0`, extracted at `D:\SGOD\SGOD-B2\inputs\week04\b1`)

## 1. Contract & Metadata Verification (`v1.1.0`)
- `dataset_version`: `v1`, `schema_version`: `v1` (present and verified).
- `dataset.dataset_identity_hash`: `4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b` (matches `results/preprocessing/week03/dataset_manifest.json`).
- `input_index_fingerprint_sha256`: `81ee84a9cdf5bd758474f497d51ead50538a8e545e27cdeb22b993820eecd448` (independently recomputed and matched).
- `train_membership_hash_sha256`: `c6ee2afd91afdd6f346d492150441f527c4c53096d493110448421109721bcaa` (independently recomputed and matched).
- `checksums.sha256`: `15/15` client `.npy` files matched SHA-256.

## 2. Independent Validation Results (3 Core Scenarios)
- `iid_K5_seed42`: `PASS` (`9,777,415` rows, `5` clients, `0` duplicates, `0` overlap, `0` leakage, `100%` train coverage, `mean_tv=1e-06`).
- `label_K5_a0.5_nsiid_seed42`: `PASS` (`9,777,415` rows, `5` clients, `0` duplicates, `0` overlap, `0` leakage, `100%` train coverage, `mean_tv=0.08631`).
- `time_K5_seed42`: `PASS` (`9,777,415` rows, `5` clients, `0` duplicates, `0` overlap, `0` leakage, `100%` train coverage, `mean_tv=0.00765`).
