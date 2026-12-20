# W06-B2 Blockers & Post-W05 Dependency Reconciliation

- **Worktree base:** `d7d2acf` | **Latest `origin/main`:** `9eef8ec` (PR #41, #44, #45, #46 merged)
- **Resolved upstream:** `RESOLVED_AND_VERIFIED` — 17/12 A→B checkpoint/API handoff (`checkpoints/w05_a2/*.pt`, `docs/model_interface.md`).
- **Available on `origin/main` (`9eef8ec`):** `src/fl/server.py`, `src/integration/fl_e2e_bridge.py`, `src/w05_a4/guards.py`, `results/w05_a4/weakness_catalog_w06.json`.
- **Available on unmerged remote branches only:** `outputs/w05_b3/smoke_c4_w5/local_round_report.json` (`origin/feature/P2-W5-C4-fl-integration-smoke`), `results/weights_serialization/w05_c3_real_multiround.json` (`origin/feature/P2-W05-C3-multiround-audit`).

## Active Blockers
- `LOCAL_ENVIRONMENT_BLOCKER`: `models/w04_a2/mlp_baseline.py:23` (`from datetime import UTC, datetime`) không chạy trên Python 3.10.11 (`.venv-w05`); `flwr` chưa cài (`flwr: False`).
- `PENDING_OFFICIAL_DECISION`: `22/12` `experiment_config` agreement, `D-02`, `D-05`, `DEC-002..009`.
- `REPORTED_COMPLETE_BUT_ARTIFACT_UNAVAILABLE`: 5/8 kịch bản Dirichlet của B1 mới có `client_summary.csv`, chưa có full `.npy` cục bộ (`NOT_VERIFIABLE` cho materialization/FL).
