# Post-Phase-1 Acceptance Reconciliation — SGOD-P2-W04-B2

**Audit Date:** 2026-12-06<br>
**Inspected Refs (Read-Only):** `origin/main` (`2cb420e`), `origin/feature/P1-W3-C3-harden-pipeline-validation-and-refresh-acceptance-evidence` (`0c7e49a`)<br>
**Current Branch:** `feature/P2-W4-B2-partition-validation` (`e2c1f24`)

---

## 1. Team-Reported Status vs. Independently Verified Evidence

| Item | Team Progress Report (06/12/2026) | Independently Verified Repository Evidence |
|---|---|---|
| **Stage 1 Completion** | Reported all 11 W03 tasks and Phase 1 completed; pipeline locked 04/12. | `origin/main` (`2cb420e`) merged PR #15 (`feature/P1-W3-B3-tensor-dataloader-review`) after PR #13 (`e2c1f24`). |
| **C3 Acceptance Scope** | Acceptance and artifact integrity evidence prepared. | `results/c3/week03/acceptance_summary.json` (both `origin/main` and unmerged `0c7e49a`) explicitly lists limitations: `"Tests use synthetic data."` and `"Full HCRL dataset preprocessing (~17.55 million rows) is not performed."` |
| **PR #16 Status** | — | Branch `origin/feature/P1-W3-C3-harden-pipeline-validation-and-refresh-acceptance-evidence` (`0c7e49a`) is **unmerged** (2 commits ahead of `e2c1f24`). |
| **B3 Partition Readiness** | — | `README_W03_B3.md` and `docs/w03_b3/partition_readiness_checklist.md` on `origin/main` explicitly keep `partition_ready = false` until DEC-002, DEC-003, DEC-004, DEC-008, and feature/scaling contracts are approved. |
| **Formal Mentor Sign-Off / Tags** | — | `git tag -l` is empty; no written mentor approval document exists in the repository. |
| **Clean Data Availability** | Clean data and data dictionary prepared. | `SGOD-P1-W03-B1/docs/data_dictionary_v1.md` is `v1.0-rc1` with `[CHỜ]` items. Full clean normalized dataset is not in the repo; raw HCRL SHA-256 hashes match. |

---

## 2. Confirmed vs. Pending Technical Contracts

- **Confirmed / Locked Baseline:**
  - 5 HCRL raw files (`17,558,346` rows) with matching SHA-256 (`dataset_identity_hash = 4914f525...`).
  - Canonical observation identity: `(source_file, source_line)` (`0-based` in `can_parser.py` / W04-B1; `parse_observation_id` supports `>= 0`).
  - Purged temporal split parameters: `seed=42`, `70/15/15`, `gap_frac=0.01`, `shared_tail_policy="exclude"` (implemented as default, pending mentor formal confirmation).
- **Still Pending Mentor / Team Confirmation:**
  - `DEC-002` (shared tail `exclude` formal sign-off), `DEC-003` (binary vs 5-class multiclass), `DEC-004` (official FL client definition & IID/Non-IID strategy), `DEC-005`/`BLK-001` (`label_provenance` string conflict & 18-col schema v2), `DEC-008` (NaN fill strategy & split fractions), `K` (number of FL clients), and `W04-A1` model/tensor interface (due 09/12).
