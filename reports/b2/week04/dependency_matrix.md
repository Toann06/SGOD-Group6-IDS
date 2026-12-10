# Dependency Matrix — SGOD-P2-W04-B2

**Last Updated:** 2026-12-10

| Dependency | Owner | Current Status | Impact on W04-B2 | Mitigation / Resolution |
|---|---|---|---|---|
| **W04-B1 Core-3 Partitions (`tool_version: 1.1.0`)** | B1 | **RESOLVED** (`B1_for_B2_clients_core3.zip` + `B1_for_B2_index.zip` delivered locally) | Real-data validation executed on 3 core scenarios | Independently verified `PASS` (`21/21` checks, `9,777,415` train rows each). |
| **B1 Version & Identity Metadata (`v1.1.0`)** | B1 | **RESOLVED** (`dataset_version`, `schema_version`, `dataset_identity_hash` present) | `PV14` / `PV15` / `PV20` / `PV21` pass | Verified against Week 3 `dataset_manifest.json` (`4914f525...`). |
| **Remaining 5 B1 Scenarios (`c566c63`)** | B1 | **OPEN** (not packaged in `B1_for_B2_clients_core3.zip`) | `NOT_VERIFIABLE` locally | Documented scope in `BLOCKERS.md` and `acceptance_traceability_matrix.md`. |
| **W04-A1 Contract (`91b85d2`, `v1.0.2-draft-aligned`)** | A1 | **AUDITED (UNMERGED)** (`READY_FOR_REVIEW_WITH_OPEN_DECISIONS`) | Compatible with W04-B2 (`a1_contract_compatibility_audit.md`) | `DEC-002`, `DEC-003`, `DEC-004`, `DEC-008`, `K=5`, `source_line` offset remain `PENDING_CONFIRMATION`. |
| **Phase-1 Mentor Acceptance** | Mentor | **OPEN** (`origin/main` `0e452c7` keeps `DEC-002/003/004/008` pending) | Real-data acceptance remains provisional pending formal sign-off | Documented in `post_phase1_reconciliation.md` & `decision_log.md`. |
| **Python `.venv`** | Shared B2 | `Python 3.10.11`, `numpy 2.2.6` (`torch`/`matplotlib`/`requests`/`yaml` absent) | No impact on W04-B2 (`244/244 PASS`); blocks upstream `test_w3_loader.py` | Zero-dependency SVG charts; no unauthorized `.venv` installs. |
