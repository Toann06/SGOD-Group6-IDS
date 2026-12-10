# Blockers — SGOD-P2-W05-B2

**Last Updated:** 2026-12-10 (Phase 1B Complete)

---

## 1. Environment & Upstream Code Blockers
1. **Upstream Python 3.11+ `datetime.UTC` in A2/A3 (`BLOCKED_BY_DEPENDENCY` on Python 3.10.11):**
   - **Affected suites:** `tests/w04_a2`, `tests/w04_a3`, `tests/test_fl_server.py` (collection error: `ImportError: cannot import name 'UTC' from 'datetime'`).
   - **Exact locations:** `models/w04_a2/mlp_baseline.py:23`, `training/w04_a2/train_mlp_baseline.py:25`, `training/w04_a3/eval_cfg0_vs_cfga.py:9`.
   - **Impact on W05-B2:** Does **not** block Phase 2 local dataloader & label alignment (`B2` code runs cleanly on Python `3.10.11`), but blocks direct import of `models.w04_a2.MLPBaseline` in `.venv-w05` unless A2/A3 replace `UTC` with `timezone.utc` or C4/team standardizes on Python 3.11+.

## 2. External Milestones & Missing Artifacts (Preserved Open)
2. **Official A → B Model Checkpoint/API Milestone (`17/12/2026`):** `PENDING` (A2 100k checkpoint on `main` is provisional; architecture `D-02`, window length `DEC-009`, and feature profile `DEC-007` await confirmation).
3. **B + C Integration FL Round (`19/12/2026`):** `PENDING` (`flwr` deferred; B3 prototype still linear NumPy `d=18, C=2`).
4. **Remaining 5 B1 Partition Scenarios (`a1.0`, `a0.1`, etc.):** `MISSING` locally (only core-3 delivered in `B1_for_B2_clients_core3.zip`).
5. **Full 17.56M `w3_c1` Export:** `MISSING` locally (only 3,000-line/file smoke test exists in C1 docs).

## 3. Pending Cross-Team & Mentor Decisions (Do Not Resolve Unilaterally)
6. **`source_line` Indexing Convention Conflict:** `0-based` (`B1`/`B2`) vs `1-based` (`C1`/`C2`, `C1 = B1 + 1`). Explicit adapters required only at integration boundaries.
7. **Pending Decisions:** `DEC-002` (shared tail `exclude`), `DEC-003` (`binary` vs `multiclass`), `DEC-004` (client definition & `K=5`), `DEC-005` (`label_provenance`), `DEC-007` (`18f`/`23f`/`22f` & FL scaling), `DEC-008` (NaN fill & split), `DEC-009` (`sequence_length`), `D-02` (model architecture), `D-05` (Flower transport).
8. **Formal Approvals:** `A1` `model_interface.md` and `fl_contract.md` (`v1.0.2-draft-aligned`) remain pending formal mentor confirmation.
