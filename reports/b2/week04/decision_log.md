# Decision Log — SGOD-P2-W04-B2

**Task ID:** SGOD-P2-W04-B2<br>
**Last Updated:** 2026-12-09

## 1. Pending Decisions (Require Mentor / Team Confirmation)
- `DEC-002`: Shared tail `exclude` policy (provisional; pending formal mentor confirmation).
- `DEC-003`: Binary (`0/1`) vs 5-class multiclass (`normal/dos/fuzzy/gear/rpm`).
- `DEC-004`: Official FL client definition, `K` (`5` assumed by B1, unconfirmed with A1/C4), and IID/Non-IID strategy.
- `DEC-005` / `BLK-001`: Schema v2 & `label_provenance` string conflict (`observed` vs `observed_flag`).
- `DEC-008`: Split fractions (`70/15/15`), `gap_frac` (`0.01`), and NaN fill strategy.
- `W04-A1`: Model/tensor interface contract (not yet delivered).

## 2. W04-B2 Technical Decisions (Within B2 Scope)
- `W04-B2-01`: Modular FL validation package under `src/federated/` and `tests/federated/`.
- `W04-B2-02`: Zero-dependency SVG charts (no `.venv` modification).
- `W04-B2-03`: Strict fail-closed `NOT_VERIFIABLE` when explicit membership evidence is missing or aggregate-hash-only.
- `W04-B2-04`: Support `0-based` `source_line >= 0` (matching `can_parser.py` and W04-B1) and B1 `.npy`/`.npz` format via `DataAdapter.load_b1_partition_dir()` / `load_b1_index_npz()` without weakening `PV14`/`PV15`.
- `W04-B2-05` *(2026-12-09)*: Added memory-scalable vectorized `packed_validator.py` (`PV01`–`PV21`) using packed `int64` keys, `allow_pickle=False`, strict `dtype`/`shape` validation, SHA-256 checksum verification (`PV20`), and independent B1 fingerprint/membership-hash/stats reconciliation (`PV21`).
