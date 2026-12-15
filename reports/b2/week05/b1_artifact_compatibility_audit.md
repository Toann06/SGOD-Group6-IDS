# B1 Artifact Compatibility Audit — SGOD-P2-W05-B2

**Audit Date:** 2026-12-15
**Branch:** `feature/P2-W5-B2-local-dataloader` (`9f3eebc157b3fc14fc8c21bfe9af6cb4f211cb2b`, PR #33)
**Scope:** Verification-only audit of B1's materialized datasets against W05-B2 outputs (`D:\SGOD\SGOD-B2\outputs\week05\full\`) and `index.npz`.

---

## 1. Audited B1 Artifacts (`D:\SGOD\`)

| Artifact | Size (B) | Internal Layout |
|---|---:|---|
| `B1_train_iid.zip` | 129,126,828 | `iid_K5_seed42/client_{0..4}/train/{X.npy, y.npy, metadata.csv, report.json}` + `README.md` |
| `train_label_a0.5_nsiid.zip` | 128,139,194 | `label_K5_a0.5_nsiid_seed42/client_{0..4}/train/{X.npy, y.npy, metadata.csv, report.json}` |
| `B1_train_time.zip` | 112,525,608 | `time_K5_seed42/client_{0..4}/train/{X.npy, y.npy, metadata.csv, report.json}` + `README.md` |
| `B1_val_test.zip` | 44,247,696 | `val/{X.npy, y.npy, metadata.csv, report.json}` & `test/{...}` + `README.md` |
| `export_eval_data.py` | 2,703 | Exports `val` (`1,912,480`) & `test` (`2,027,224`) in `CANFrameDataset` layout |

---

## 2. Membership, Feature, Label & Isolation Verification

Chunked bounded-memory audit (`250,000` rows/chunk, `peak_rss_mb = 835.57 MB`) across all `15` train clients + `val` + `test`:
- **1-based to 0-based `source_line` conversion:** `100%` of B1 `metadata.csv` rows have `source_line >= 1` (`line_lt1 = 0`). Converting `(source_id << 32) | (source_line - 1)` matched W04 `client_*.npy` and W05-B2 `keys.npy` 100%.
- **Exact row-order & membership equivalence (`3/3` core scenarios, `15/15` clients):**
  - `iid_K5_seed42` (`9,777,415` rows): `exact_row_order_match = true`, `sorted_membership_equiv = true`, `0` duplicates, `0` cross-client overlap, `0` unknown.
  - `label_K5_a0.5_nsiid_seed42` (`9,777,415` rows): `exact_row_order_match = true`, `sorted_membership_equiv = true`, `0` duplicates, `0` cross-client overlap, `0` unknown.
  - `time_K5_seed42` (`9,777,415` rows): `exact_row_order_match = true`, `sorted_membership_equiv = true`, `0` duplicates, `0` cross-client overlap, `0` unknown.
- **Row-level feature & label equivalence:** `x_row_mismatches = 0` (`X.npy`, `float32 (N_k, 18)`), `y_row_mismatches = 0` (`y.npy`, `int64 (N_k,)`), and `meta_y_mismatches = 0` (`metadata.csv` `mapped_label` & `attack_type`) across all `3 × 9,777,415` rows.
- **Train/validation/test isolation:** `non_train_rows = 0` on all `15` train clients; `val` (`1,912,480` rows) & `test` (`2,027,224` rows) had `dups = 0`, `unknown = 0`, `wrong_split = 0`, `y_mismatch_vs_index = 0`, and `val_test_overlap = 0`.

---

## 3. DataLoader Compatibility Smoke Tests (`peak_rss_mb = 874.23 MB`)

- **`LocalClientDataset` directly on B1 `client_0/train/`:** Correctly **failed closed** with `FileNotFoundError: ... missing required client files ['keys.npy', 'client_manifest.json']`. `LocalClientDataset` does **not** directly support B1's `C1` layout.
- **`CANFrameDataset` (`src/dataloader.py`) on B1 artifacts (`5/5 PASS`):**
  - `iid_K5_seed42/client_0` (`1,955,484` rows, `2.58s`) -> **PASS**
  - `label_K5_a0.5_nsiid_seed42/client_3` (`1,852,856` rows, missing `rpm=0`, `2.40s`) -> **PASS**
  - `time_K5_seed42/client_0` (`1,955,483` rows, `2.57s`) -> **PASS**
  - `val` (`1,912,480` rows, `2.37s`) -> **PASS**
  - `test` (`2,027,224` rows, `2.57s`) -> **PASS**
  - All returned `num_classes = 5`, `label_mode = "multiclass"`, `X: torch.float32 (256, 18)`, `y: torch.int64 (256,)`.

---

## 4. Two Supported Integration Paths (B1 vs. B2)

| Dimension | Path A: B1 Materialized Layout + `CANFrameDataset` | Path B: B2 Materialized Layout + `LocalClientDataset` |
|---|---|---|
| **Directory Structure** | `<scenario>/client_<0..4>/train/` & `val_test/{val,test}/` | `<scenario>/<client_id>/` (`iid-01`, `label-01`, `time-01`) |
| **DataLoader Class** | `CANFrameDataset` / `create_dataloader` (`src/dataloader.py`) | `LocalClientDataset` / `create_client_dataloader` (`src/federated/local_dataloader.py`) |
| **Metadata & Identity** | `metadata.csv` (`1-based` `source_line`) + `report.json` | `keys.npy` (`int64` packed `0-based`) + `client_manifest.json` |
| **Integrity Guarantees** | `report.json` shape/dtype/counts + `metadata.csv` alignment | `artifact_sha256` per-file SHA-256 + monotonic `keys.npy` + `dataset_identity_hash` |
| **Supported Label Modes** | `multiclass` (`5` classes, fixed by `report.json`) | `multiclass` (`C=5`) & `binary` (`C=2`, derived without duplicating `X.npy`) |
| **Data Equivalence** | **100% bit-for-bit identical `X.npy` and `y.npy`** | **100% bit-for-bit identical `X.npy` and `y.npy`** |

---

## 5. Conclusion

No source-code changes or checksum relaxations are required in PR #33. Both materialized layouts contain identical `X.npy` and `y.npy` data. Documentation has been updated to guide B3 and C2 on selecting the appropriate loader path.
