# Blockers — SGOD-P2-W04-B2

**Last Updated:** 2026-12-10 (Post-`origin/main` `0e452c7` & A1 `91b85d2` Integration Audit)

1. **B1 Core-3 Real Partition & Index Artifacts (`B1_for_B2_clients_core3.zip`, `B1_for_B2_index.zip`):**
   - Status: **RESOLVED** for 3 core scenarios (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`).
2. **Remaining 5 B1 Scenarios (`a1.0`, `a0.1`, etc. on `c566c63`):**
   - Status: **OPEN (`NOT_VERIFIABLE` locally)** — not packaged in `B1_for_B2_clients_core3.zip`.
3. **Phase-1 Formal Mentor Approval & Pending Team Decisions:**
   - Status: **OPEN** — `DEC-002`, `DEC-003`, `DEC-004` (`K=5`), `DEC-008`, and `source_line` (`0-based` B1/B2 vs `1-based` C1/C2) remain pending mentor/team confirmation.
4. **W04-A1 Contract (`origin/feature/P2-W04-A1-model-interface-and-fl-contract` @ `91b85d2`):**
   - Status: **AUDITED (UNMERGED)** — compatible with W04-B2 (`a1_contract_compatibility_audit.md`); retains `READY_FOR_REVIEW_WITH_OPEN_DECISIONS`.
5. **Upstream `torch`/`matplotlib`/`requests`/`yaml` Absent in Shared B2 `.venv`:**
   - Status: **OUT_OF_SCOPE_FOR_W04_B2** — W04-B2 uses zero-dependency SVG charts (`244/244 PASS`); upstream `tests/test_w3_loader.py` requires `torch`.
