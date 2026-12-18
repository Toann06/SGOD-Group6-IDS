# Local DataLoader Design — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Branch:** `feature/P2-W5-B2-local-dataloader` (`e798359e63363270f9698e6fd7ecae1595a3d143`)
**Module:** `src/federated/local_dataloader.py`

---

## 1. Public Interfaces

### `LocalClientDataset(torch.utils.data.Dataset)`
- Reads Phase 2 materialized client shards (`X.npy`, `y.npy`, `keys.npy`, `client_manifest.json`) via `np.load(..., mmap_mode="r", allow_pickle=False)` without loading the dataset into RAM.
- Supports `task_mode="multiclass"` (`C=5`, `("normal", "dos", "fuzzy", "gear", "rpm")`) and `task_mode="binary"` (`C=2`, `("normal", "attack")`, derived from `y != 0` without duplicating `X.npy`).
- Validates manifest schema, feature order (`hcrl_frame_18`), `client_id`, `scenario`, `dataset_identity_hash`, `input_index_fingerprint_sha256`, SHA-256 artifact checksums (chunked streaming), shapes/dtypes, chunked finiteness, `[0, 4]` label bounds, and strictly ascending `keys.npy`.
- Preserves `num_classes=5` globally in `multiclass` mode even when a client lacks classes.
- Pickling-safe for Windows multiprocessing (`__getstate__` drops mmap handles; workers re-open read-only mmaps lazily).
- `__getitem__(index)` copies a single row (`np.array(self._x[index], dtype=np.float32, copy=True)`) so tensor mutations never write to read-only mmap files.

### `create_client_dataloader(...) -> torch.utils.data.DataLoader`
- Validates `batch_size >= 1`, `num_workers >= 0` (default `0` for Windows), `seed`, `shuffle`, `drop_last`, `pin_memory`.
- Uses `torch.Generator().manual_seed(seed)` when `shuffle=True` and `len(dataset) > 0`.
- Handles empty clients (`allow_empty_client=True`) safely by disabling sampler shuffle on 0-length datasets and returning an empty iterator.

### `compute_dataloader_accounting(n_k, batch_size, drop_last) -> dict`
- Explicitly separates `n_k` (total eligible local training samples) from `num_batches`, `processed_samples`, and `dropped_samples` when `drop_last=True`.
