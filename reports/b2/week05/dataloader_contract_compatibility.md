# DataLoader Contract Compatibility — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Runtime:** `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe` (`Python 3.10.11`, `torch==2.6.0+cpu`)

| Contract Item | Authoritative Requirement | `LocalClientDataset` / `create_client_dataloader` | Status |
|---|---|---|---|
| **Materialized Schema** | `X.npy` `float32 (N_k, 18)`, `y.npy` `int64 (N_k,)`, `keys.npy` `int64 (N_k,)`, `client_manifest.json` | Validated strictly on init + optional chunked SHA-256 verification | `CONFIRMED_ALIGNED` |
| **Feature Order (`18f`)** | `hcrl_frame_18` (`can_id_int`, `dlc`, `data_0..7`, `payload_mask_0..7`) | Exact list equality checked against `FRAME_FEATURES_WITH_ID` | `CONFIRMED_ALIGNED` |
| **Tensor Shapes & Dtypes** | Batch `X`: `torch.float32 (B, 18)`; `y`: `torch.int64 (B,)` | Verified for `frame_2d`; compatible with `A1 model_interface.md` & `A2 MLPBaseline` | `CONFIRMED_ALIGNED` |
| **Multiclass Mapping (`C=5`)** | `0:normal, 1:dos, 2:fuzzy, 3:gear, 4:rpm` | Global `num_classes=5` preserved even when client lacks classes | `CONFIRMED_ALIGNED` (`DEC-003` pending mentor) |
| **Binary Mapping (`C=2`)** | `0:normal, 1:attack` (`y != 0`) | Derived on-the-fly from `y.npy` without duplicating `X.npy` | `CONFIRMED_ALIGNED` (`DEC-003` pending mentor) |
| **`n_k` & Accounting** | `fl_contract.md`: `n_k` = exact eligible local train samples (`int`) | `dataset.n_k == len(dataset)`; `compute_dataloader_accounting()` separates `n_k` from `processed_samples` | `CONFIRMED_ALIGNED` |
| **`source_line` Identity** | `0-based` packed `int64` `(source_id << 32) | source_line` | Preserved in `keys.npy`; `float32` `X` never used as identity | `CONFIRMED_ALIGNED` |
| **Upstream `MLPBaseline` Import** | `models/w04_a2/mlp_baseline.py:23` uses Python `3.11+` `datetime.UTC` | Cannot import `MLPBaseline` in `Python 3.10.11` `.venv-w05` without upstream fix | `UPSTREAM_INCOMPATIBLE_PYTHON_3_10` |
