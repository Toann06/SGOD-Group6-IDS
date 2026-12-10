# Materializer Implementation Report — SGOD-P2-W05-B2

**Date:** 2026-12-10
**Branch:** `feature/P2-W5-B2-local-dataloader`
**Module:** `src/federated/client_materializer.py`

---

## 1. Implemented Capabilities

- **Authoritative Input & Contract Enforcement:**
  - `load_validated_index()` validates `index.npz` (`src`, `line`, `label`, `cls`, `split`), `0-based` line domain, and `input_index_fingerprint_sha256`.
  - `_validate_and_collect_clients()` verifies `partition_map.json`, `checksums.sha256`, `dataset_identity_hash`, `membership_hash_sha256`, strict ascending `int64` keys, zero intra-client duplicates, zero cross-client overlap, zero unknown keys, and zero `val`/`test`/`purged`/`excluded_shared_tail` leakage.
- **Single-Pass Memory-Bounded Streaming (`materialize_b1_scenario()`):**
  - Groups all requested `(source_id, source_line)` keys by `source_id` (`0..4`) so each raw HCRL file is streamed at most once in line order.
  - Strictly parses CAN ID (`0..0x1FFFFFFF`), `DLC` (`0..8`), exact `DLC` hex payload bytes (`00..ff`), and CSV `R`/`T` flags or TXT format via `parse_raw_hcrl_line()` — fails closed (`ValueError`) on any malformed requested row.
  - Writes `X.npy` (`float32 (N_k, 18)`), `y.npy` (`int64 (N_k,)`), and `keys.npy` (`int64 (N_k,)`) via `np.lib.format.open_memmap(..., mode="w+")` into atomic `.tmp_*` directories, computes SHA-256 checksums, writes `client_manifest.json`, closes mmap handles (`_close_memmap()`), and renames atomically.
- **No Feature Duplication Between Binary & Multiclass:**
  - Stores canonical `multiclass` labels (`0..4`) in `y.npy`; `binary` labels are derived deterministically via `(y != 0).astype(int64)` without duplicating `X.npy`.
- **Explicit Boundary Indexing Adapter:**
  - `convert_c1_line_to_b1(line_1based)` converts `1-based` C1/C2 lines (`line - 1`) and rejects `bool` or `< 1`.
