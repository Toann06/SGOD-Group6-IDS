# Gap Analysis — SGOD-P2-W04-B2

| Area | Current State in Repo | Target State for W04-B2 | Gap | Action |
|---|---|---|---|---|
| **Federated Codebase** | `federated/.gitkeep` only; no `src/federated/` | Modular FL partition validation & client distribution package | Missing package structure | Create `src/federated/` (`__init__.py`, `contracts.py`, `partition_validator.py`, `partition_leakage_audit.py`, `client_distribution.py`, `mock_fixtures.py`, `cli.py`). |
| **Split Membership Evidence** | `split_manifest.json` has only aggregate `membership_hashes` on 50k sample | Explicit observation ID sets for `train`, `val`, `test`, `purged`, `excluded_shared_tail` | Cannot verify row-level membership from aggregate hashes | Support explicit membership evidence adapters (DataFrame/CSV/JSON/Parquet) and return `NOT_VERIFIABLE` when evidence is absent or incomplete. |
| **Partition Contract** | No formal partition validation contract | Explicit `PartitionContract` supporting overlap/coverage rules | Unspecified whether overlap or partial train coverage is allowed | Parameterize `allow_cross_client_overlap` and `require_full_train_coverage` in `PartitionContract` (no hardcoded B1 strategy assumptions). |
| **Client Distribution & Charts** | No client distribution stats or charts; `matplotlib` not in `.venv` | JSON, CSV, Markdown summary, class distribution chart, sample count chart | Missing stats & zero-dep charting | Implement `client_distribution.py` with JSON/CSV/MD + pure-Python SVG chart generation labeled `MOCK` or `REAL`. |
| **Tests & Edge Cases** | 0 FL tests | Comprehensive unit + edge-case + mock integration tests | Missing test suite | Create `tests/federated/` covering all 28+ required edge cases and reproducibility. |
| **Real Data Readiness** | No B1 partition artifact | Ready-to-run CLI & input contract for B1 handoff | Missing B1 handoff spec | Document exact input contract & blockers in `BLOCKERS.md` and `integration_handoff.md`. |
