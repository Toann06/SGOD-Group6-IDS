# W06-B2 Blockers & Post-W05 Dependency Reconciliation

- **Worktree base:** `d7d2acf` (pushed commit `97492e9`) | **Latest `origin/main`:** `9eef8ec` | **B1 W06 branch:** `c275129`
- **Resolved:** `RESOLVED_AND_VERIFIED` — `datetime.UTC` blocker đã được giải quyết bằng môi trường độc lập `D:\SGOD\SGOD-B2\.venv-w06-py311` (Python `3.11.9` + `torch==2.6.0+cpu`), chạy thành công 3 kịch bản core trên `src/integration/fl_e2e_bridge.py` (`fl_bridge_smoke.json`, `preliminary_core3_fl_smoke.json`).
- **Remaining Local Blocker:** `flwr` chưa cài trong `.venv-w06-py311` (chỉ cần nếu chạy network Flower client; bridge nội bộ đã chạy không cần `flwr`).
- **Pending External Decisions:** `22/12` `experiment_config_w06.json` lock (chọn `nsiid` vs Dirichlet thuần `label_K5_a0.5_seed42`), `D-02`, `D-05`, `DEC-002..009`.
- **Reported Complete But Artifact Unavailable Locally:** 5/8 kịch bản Dirichlet còn lại chưa có full `.npy` trên máy B2 (`NOT_VERIFIABLE` cho full materialization/FL tại chỗ).
