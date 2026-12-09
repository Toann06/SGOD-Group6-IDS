# Input Audit — SGOD-P2-W04-B2

**Task ID:** SGOD-P2-W04-B2 (REQ-05)<br>
**Branch:** `feature/P2-W4-B2-partition-validation`<br>
**Last Updated:** 2026-12-06 (Post-Phase-1 & B1 Audit)

---

## 1. Stage 1 Baseline & Reconciliation (`origin/main` @ `2cb420e`)
- **Dataset:** HCRL Car-Hacking (`17,558,346` rows across 5 files; `dataset_identity_hash = 4914f525...`), SHA-256 verified.
- **Schema:** `v1` (16 cols in `schema_v1.md`) / proposed `v2` (18 cols in `SGOD-P1-W03-B1/docs/data_dictionary_v1.md`, `DEC-005`/`BLK-001` pending mentor).
- **Observation Identity:** `(source_file, source_line)` (`0-based` in `can_parser.py` & W04-B1; `parse_observation_id` accepts `>= 0`).
- **Acceptance Scope:** `results/c3/week03/acceptance_summary.json` (both `origin/main` and unmerged `0c7e49a`) states tests use synthetic data and full HCRL preprocessing (~17.55M rows) is not performed. `README_W03_B3.md` keeps `partition_ready = false`. No Git tag or written mentor sign-off exists.

## 2. W04-B1 Integration Inputs (`origin/feature/P2-W04-B1-client-partitions` @ `c566c63`)
- **Committed on B1 branch:** `partition_map.json`, `partition_stats.csv`, `checksums.sha256` for 8 scenarios (`K=5`, `seed=42`, `train_rows=9,777,415`).
- **Missing from repo (gitignored):** `client_*.npy` (`int64` packed keys) and `data/partitions/_cache/index.npz`.
- **Provisional W03 Exclusion:** `results/preprocessing/week03/provisional_ids_sample/` (`NOT_READY_FOR_TRAINING.txt`) remains untouched and unused.
