# ClickUp Report Draft — SGOD-P2-W06-B2 (REQ-05)

- **Trạng thái:** Ready for Review (Implementation) / Pending External Lock (Final Acceptance)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments`
- **Đã hoàn thành:**
  1. Kiểm toán phân bố 5 lớp từng node trên 8 kịch bản B1 (`9,777,415` train rows/kịch bản, 0 sai lệch `n_k`), tách bạch 3 kịch bản core full-verified và 5 kịch bản statistics-only.
  2. Xuất bảng so sánh TV distance / Shannon entropy / Gini (`w06_scenario_comparison.csv`, `w06_node_class_distribution.csv`) và biểu đồ `w06_8scenario_tv_heterogeneity.svg`.
  3. Chuẩn bị `experiment_matrix.json` (18 lượt chạy) và test (`3 passed` targeted, `263 passed` regression).
- **Blockers bên ngoài:**
  - `models/w04_a2/mlp_baseline.py:23` dùng `datetime.UTC` (Python 3.11+) chặn `fl_e2e_bridge` trên Python 3.10.11.
  - Chờ `22/12` chốt `experiment_config`, quyết định mentor (`D-02`, `DEC-002..009`) và 5 kịch bản Dirichlet full `.npy`.
