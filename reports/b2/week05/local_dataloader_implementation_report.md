# Local DataLoader Implementation Report — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Branch:** `feature/P2-W5-B2-local-dataloader`
**Module:** `src/federated/local_dataloader.py`

---

## 1. Implemented Components

- `LocalClientDataset(Dataset)`:
  - Memory-mapped (`np.load(..., mmap_mode="r", allow_pickle=False)`) reader for materialized `X.npy`, `y.npy`, `keys.npy`, and `client_manifest.json`.
  - Validates schema (`1.0.0`), `hcrl_frame_18` feature order, `source_line_base=0`, `client_id`, `scenario`, `dataset_identity_hash`, `input_index_fingerprint_sha256`, chunked SHA-256 checksums, shapes/dtypes, chunked finiteness, `[0, 4]` label bounds, and strictly ascending `keys.npy`.
  - Supports `task_mode="multiclass"` (`C=5`) and `task_mode="binary"` (`C=2`, derived as `y != 0` without duplicating `X.npy`).
  - Pickling-safe (`__getstate__` drops mmap handles for Windows `spawn` workers).
  - Returns writable per-sample copy (`torch.float32 (18,)`, `torch.int64 ()`).
- `create_client_dataloader(...)`:
  - Deterministic `torch.Generator().manual_seed(seed)` when `shuffle=True` and `len(dataset) > 0`; safe `num_workers=0` Windows default; handles empty clients safely.
- `compute_dataloader_accounting(n_k, batch_size, drop_last)`:
  - Separates `n_k` from `num_batches`, `processed_samples`, and `dropped_samples`.

## 2. Reproduction Command

```powershell
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/federated/test_local_dataloader.py -v
```
