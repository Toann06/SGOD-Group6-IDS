# Acceptance Traceability Matrix (DoD) — SGOD-P2-W05-B2 (REQ-05)

**Date:** 2026-12-11

| Criterion | Code / Test Evidence | Report / Artifact Evidence | Status |
|---|---|---|---|
| **1. Materialize local client partitions on real data without full-RAM load** | `src/federated/client_materializer.py` (`materialize_b1_scenario`, `open_memmap`) | `phase4_full_materialization_report.md` (`3` core scenarios × `9,777,415` rows, `2,461.68 MiB` outside Git) | **PASS** |
| **2. Verify 100% label alignment & train-only isolation** | `src/federated/label_alignment.py` (`LA01`–`LA07`) | `phase4_full_label_alignment_report.md` (`0` mismatches, `0` duplicates/overlap/leakage across `15/15` clients) | **PASS** |
| **3. PyTorch `LocalClientDataset` & `create_client_dataloader`** | `src/federated/local_dataloader.py` (`mmap_mode="r"`, `torch.Generator`) | `local_dataloader_implementation_report.md`, `phase4_full_dataloader_report.md` (`15/15` full client datasets validated) | **PASS** |
| **4. Preserve global class mapping on Non-IID missing-class clients** | `LocalClientDataset` (`num_classes=5`), `test_missing_class_preserves_global_num_classes` | `phase4_scenarios_summary.md` (`label-04` `rpm=0`, `num_classes=5` preserved) | **PASS** |
| **5. Unit, edge-case & B2 regression tests** | `tests/federated/test_client_materializer_and_alignment.py` (`10`), `test_local_dataloader.py` (`6`) | `final_test_report.md` (`260/260` B2 regression PASS) | **PASS** |
| **6. Remaining 5 B1 Dirichlet scenarios** | `packed_validator.py` / `client_materializer.py` | `phase4_scenarios_summary.md` | **NOT_VERIFIABLE** (not delivered locally) |
| **7. Official 17/12 A→B checkpoint & 19/12 B+C FL round** | `dataloader_contract_compatibility.md` | `BLOCKERS.md`, `integration_handoff.md` | **PENDING** (external milestones + `datetime.UTC` on Python 3.10) |
| **8. Formal B1 reviewer approval & PR merge** | `final_git_audit.md`, `pr_draft.md` | Awaiting manual commit/PR & B1 review | **PENDING** |
