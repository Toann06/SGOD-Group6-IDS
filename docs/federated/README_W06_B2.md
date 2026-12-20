# SGOD-P2-W06-B2 — Class Distribution Verification & IID vs Non-IID Experiment Preparation (REQ-05)

- **Branch:** `feature/P2-W6-B2-class-distribution-experiments`
- **Base `main`:** `d7d2acf`
- **Owner:** B2 — Huỳnh Nhật Huy
- **Reviewer:** B1

## 1. Phạm vi triển khai
1. `src/federated/w06_class_distribution.py`:
   - `audit_b1_client_stats()`: kiểm tra phân bố 5 lớp trên toàn bộ 8 kịch bản B1 (`results/client_stats/v1/client_summary.csv`), đối chiếu `expected_num_samples.json` (0 mismatches) và tách bạch `FULL_PARTITION_AND_LABEL_VERIFIED` (3 kịch bản core: `iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`) khỏi `STATISTICS_ONLY_AUDIT` (5 kịch bản Dirichlet còn lại chưa có full `.npy` cục bộ).
   - `export_w06_distribution_artifacts()`: xuất `w06_8scenario_b1_stats_audit.json`, `w06_node_class_distribution.csv`, `w06_scenario_comparison.csv`, và biểu đồ `w06_8scenario_tv_heterogeneity.svg`.
2. `src/federated/w06_experiment_runner.py`:
   - `build_experiment_matrix()`: lập ma trận 18 lượt chạy dự kiến (`3 core scenarios x 2 profiles x 3 seeds`) ở trạng thái `CONFIGURED_PENDING_OFFICIAL_LOCK`.
   - `run_bounded_fl_smoke_on_scenario()`: bridge validator gọi `src/integration/fl_e2e_bridge.py` với `is_smoke_only=True`.

## 2. Kết quả kiểm thử đã xác thực
- `tests/federated/test_w06_class_distribution.py`: **2 passed**.
- Combined B2 regression (`tests/federated tests/preprocessing tests/unit/data_validation -q`): **262 passed**.
- FL bridge smoke (`results/federated/week06/fl_bridge_smoke.json`): `BLOCKED_UPSTREAM_PYTHON_VERSION` trên Python 3.10.11 do `models/w04_a2/mlp_baseline.py:23` import `datetime.UTC` (yêu cầu Python 3.11+).

## 3. Hạn chế & quyết định chờ chốt
- 5/8 kịch bản Dirichlet chưa có full partition `.npy` cục bộ (`NOT_VERIFIABLE` cho materialization/FL).
- Chờ chốt chính thức `experiment_config` (`22/12`), quyết định `D-02`, `DEC-002..004`, `DEC-007..009`, và đồng bộ Python 3.11+ hoặc sửa upstream `models/w04_a2/mlp_baseline.py`.
