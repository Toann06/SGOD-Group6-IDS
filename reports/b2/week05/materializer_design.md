# Materializer & Label Alignment Design — SGOD-P2-W05-B2

**Date:** 2026-12-10
**Branch:** `feature/P2-W5-B2-local-dataloader` (`e798359e63363270f9698e6fd7ecae1595a3d143`)
**Scope:** Phase 2 (Materializer + Label Alignment + Tests + Controlled Real Smoke)

---

## 1. Authoritative Inputs & Contracts Verified (Phase 2A)

| Component | Authoritative Source | Verified Convention | Status |
|---|---|---|---|
| **Raw HCRL 5 Files** | `D:\SGOD\SGOD-B2\` (`DoS`, `Fuzzy`, `gear`, `RPM`, `normal_run_data.txt`) | `17,558,346` lines, `0-based` physical line index | `CONFIRMED` |
| **B1 Global Index** | `D:\SGOD\SGOD-B2\inputs\week04\b1\index\index.npz` + `index.meta.json` | `src` (`uint8`), `line` (`int32`, `0-based`), `label` (`uint8`), `cls` (`uint8`), `split` (`uint8`) | `CONFIRMED` |
| **B1 Client Partitions** | `D:\SGOD\SGOD-B2\inputs\week04\b1\partitions\v1\<scenario>\client_*.npy` | Strictly sorted `int64` keys `(source_id << 32) | source_line` (`0-based`), train-only (`9,777,415` rows) | `CONFIRMED` |
| **Feature Profile & Order** | `hcrl_frame_18` (`src/preprocessing/feature_extraction.py`, `A1`, `A2`, `A3`) | `float32 (N, 18)`: `can_id_int, dlc, data_0..7, payload_mask_0..7` | `CONFIRMED_DEFAULT` (`DEC-007` pending for `23f/22f`) |
| **Label Mapping** | `A1`, `A2`, `A3`, `B1`, `C1/C2` | `multiclass`: `0:normal, 1:dos, 2:fuzzy, 3:gear, 4:rpm` (`num_classes=5` preserved globally); `binary`: `(y != 0)` | `CONFIRMED` (`DEC-003` pending mentor) |
| **`source_line` Offset** | `B1`/`B2` (`0-based`) vs `C1`/`C2` (`1-based`) | Materializer uses canonical `0-based` keys; explicit `convert_c1_line_to_b1()` (`line - 1`) provided for boundary use only | `CONFIRMED_BOUNDARY` |
| **Within-DLC Missing Bytes** | `A1`/`A2`/`C1` (`reject`) vs `B2` doc (`IR-06`) | Materializer strictly rejects malformed/missing payload bytes within DLC (fail-closed, never silently discards) | `CONFIRMED_FAIL_CLOSED` |

---

## 2. Memory-Bounded Materializer Architecture (Phase 2B)

- **Module:** `src/federated/client_materializer.py`
- **Pre-checks (Fail-Closed):**
  1. Verify `index.npz` schema, domains, and optional `expected_index_fingerprint` / `expected_dataset_hash`.
  2. Verify `partition_map.json`, `checksums.sha256` (when present), and all `client_*.npy` keys: `1-D int64`, strictly sorted, zero intra-client duplicates, zero cross-client overlap, zero `val`/`test`/`purged`/`excluded_shared_tail` leakage, zero unknown keys.
- **Single-Pass Chunked Streaming Extraction:**
  - Group requested client keys by `source_id` (`0..4`).
  - Stream each raw HCRL file once in line order (`0-based` physical line index, `chunk_size` configurable, default `65,536`).
  - Match lines in `O(log N)` / pointer scan against the sorted target `source_line`s for that source.
  - Strictly parse CAN ID (hex `0..0x1FFFFFFF`), DLC (`0..8`), exact `DLC` hex payload bytes (`00..ff`), and CSV flag (`R`/`T`) or TXT format; raise `ValueError` on any malformed requested row.
  - Write outputs via `np.lib.format.open_memmap(..., mode="w+")` into temporary `.tmp` directories and atomically rename on completion:
    - `X.npy`: `float32 (N_k, 18)` (canonical `hcrl_frame_18`, unscaled; never used as identity)
    - `y.npy`: `int64 (N_k,)` (canonical `0..4` multiclass; binary `0/1` derived deterministically as `(y != 0)` without duplicating `X.npy`!)
    - `keys.npy`: `int64 (N_k,)` (sorted `(source_id << 32) | source_line` `0-based`)
    - `client_manifest.json`: provenance, SHA-256 checksums, `num_classes=5`, `class_order`, `source_line_base=0`, per-class & per-source counts.
- **Storage Location:** Outside Git (e.g., `D:\SGOD\SGOD-B2\outputs\week05\materialized\<scenario>\`).

---

## 3. Strict Label Alignment Verifier (Phase 2C)

- **Module:** `src/federated/label_alignment.py`
- **Checks (`LA01`–`LA08`):**
  - `LA01`: Artifact completeness, `X`/`y`/`keys` shapes & dtypes (`float32 (N_k, 18)`, `int64 (N_k,)`), finite `X`.
  - `LA02`: `keys.npy` strictly ascending, zero duplicates, exact match with `client_k.npy` (if supplied).
  - `LA03`: 100% of `keys.npy` exist in `index.npz` and belong to `split == 0` (`train` only).
  - `LA04`: 100% row-for-row `y[i] == index.cls[pos[i]]` (multiclass) and `(y[i] != 0) == index.label[pos[i]]` (binary).
  - `LA05`: `0 <= y < num_classes` (`5`), global class IDs preserved without local remapping (missing classes keep count `0`).
  - `LA06`: Reconcile per-client `class_counts` and `source_counts` against `partition_map.json` (`rows_by_class`, `rows_by_source_id`).
  - `LA07`: Optional raw-label oracle cross-check (`raw_labels` vs `y.npy`).
  - `LA08`: Deterministic `PASS` / `FAIL` / `NOT_VERIFIABLE` status (never silently repairs mismatches; returns `NOT_VERIFIABLE` if `index.npz` or `partition_map` evidence is missing).
