# SGOD-P2-W06-B2 — Class Distribution Verification & IID vs Non-IID Experiment Preparation (REQ-05)

- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (base `d7d2acf`, previous commit `97492e9`)
- **Owner:** B2 — Huỳnh Nhật Huy
- **Reviewer:** B1

## 1. Phạm vi triển khai
1. `src/federated/w06_class_distribution.py`:
   - `audit_b1_client_stats()`: kiểm tra phân bố 5 lớp trên toàn bộ 8 kịch bản B1 (`results/client_stats/v1/client_summary.csv`), đối chiếu `expected_num_samples.json` (0 mismatches) và tách bạch `FULL_PARTITION_AND_LABEL_VERIFIED` (3 kịch bản core: `iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`) khỏi `STATISTICS_ONLY_AUDIT` (5 kịch bản Dirichlet còn lại chưa có full `.npy` cục bộ).
   - `export_w06_distribution_artifacts()`: xuất `w06_8scenario_b1_stats_audit.json`, `w06_node_class_distribution.csv`, `w06_scenario_comparison.csv`, và biểu đồ `w06_8scenario_tv_heterogeneity.svg`.
2. `src/federated/w06_experiment_runner.py`:
   - `build_experiment_matrix()`: lập ma trận 18 lượt chạy dự kiến (`3 core scenarios x 2 profiles x 3 seeds`) ở trạng thái `CONFIGURED_PENDING_OFFICIAL_LOCK`.
   - `run_bounded_fl_smoke_on_scenario()`: gọi `src/integration/fl_e2e_bridge.py::run_fl_e2e_round` với `is_smoke_only=True` (trả `BLOCKED_UPSTREAM_PYTHON_VERSION` trên Python `< 3.11`).

## 2. Kết quả kiểm thử đã xác thực
- **Môi trường Python 3.11 (`.venv-w06-py311`, `reports/b2/week06/environment_py311_versions.txt`):** Python `3.11.9`, `torch==2.6.0+cpu`, `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `pytest==9.2.0` (`pip check` clean).
- `tests/federated/test_w06_class_distribution.py` + `tests/integration/test_fl_e2e_w05.py`: **7 passed** (`.venv-w06-py311`).
- Combined B2 regression (`tests/federated tests/preprocessing tests/unit/data_validation -q`): **263 passed** (`.venv-w06-py311`).
- Thực nghiệm FL sơ bộ (`results/federated/week06/preliminary_core3_fl_smoke.json`, **`PRELIMINARY_NOT_OFFICIAL_ACCEPTANCE`**): 3/3 kịch bản core (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`) đều `PASS` với `5/5` clients, `10,240` mẫu/kịch bản, `0` failed rounds.

## 3. Hạn chế & quyết định chờ chốt
- 5/8 kịch bản Dirichlet chưa có full partition `.npy` cục bộ (`NOT_VERIFIABLE` cho materialization/FL tại chỗ).
- Chờ chốt chính thức `experiment_config_w06.json` (`22/12`), quyết định `D-02`, `D-05`, `DEC-002..009`, trước khi chạy thí nghiệm chính thức (`24/12`).
