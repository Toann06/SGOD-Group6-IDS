# Label Alignment Report — SGOD-P2-W05-B2

**Date:** 2026-12-10
**Module:** `src/federated/label_alignment.py` (`verify_client_label_alignment`)

---

## 1. Verification Checks (`LA01`–`LA07`)

- **`LA01` (Schema & Integrity):** Verifies `X.npy` (`float32 (N_k, 18)`), `y.npy` (`int64 (N_k,)`), `keys.npy` (`int64 (N_k,)`), `client_manifest.json` (`hcrl_frame_18`, `feature_order`, `num_classes=5`), and chunked finiteness.
- **`LA02` (Key Ordering & B1 Match):** Verifies strictly ascending `keys.npy` (zero duplicates) and exact match with `client_*.npy` on full materialization.
- **`LA03` (Train-Only Membership):** Looks up 100% of `keys.npy` in `index.npz` and enforces `split == 0` (`train` only, `0` val/test/purged/excluded leakage).
- **`LA04` (Row-for-Row Label Alignment):** Verifies `y[i] == index.cls[pos[i]]` (`multiclass`) and `(y[i] != 0) == index.label[pos[i]]` (`binary`) for 100% of rows; never silently repairs mismatches.
- **`LA05` (Global Class Preservation):** Enforces `0 <= y < 5` without local class remapping when a Non-IID client lacks classes (e.g., `label-04` missing `rpm`).
- **`LA06` (Count Reconciliation):** Reconciles per-client `class_counts` and `source_counts` against B1 `partition_map.json` (full) or `client_manifest.json` (sampled smoke).
- **`LA07` (Optional Raw Oracle):** Cross-checks materialized `y.npy` against supplied `raw_label_oracle`.
- **Fail-Closed Statuses:** Returns `PASS`, `FAIL`, or `NOT_VERIFIABLE` (when `index.npz` or `partition_map` metadata is absent).
