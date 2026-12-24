# W06-B2 Blockers & Dependency Status

- **Updated:** `2026-12-24` | **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (`782968d`) | **CNN ref:** `aaf4ba1` (PR `#61`) | **`origin/main`:** `b8499af` (PR `#62`)
- **Resolved:**
  - `datetime.UTC` local environment blocker → `.venv-w06-py311` (Python `3.11.9` + `torch==2.6.0+cpu`).
  - `label_K5_a0.5_seed42` **SCALED** dataset → đã nhận qua `D:\SGOD\W06_scaled_subsample_data.zip` (`SHA256SUMS.txt` `85/85 OK`, `22/22` `.npy` bit-identical), đã chạy xong 3/3 seeds (`12/12` CNN scaled runs `EXIT=0`).
  - `weighted_f1` & `macro_precision` → đã tính chính xác từ `confusion/round_{best_round:03d}.json` (`derived_metrics_12runs.json`).
- **Remaining Blockers (chưa hoàn tất full W06):**
  - `MISSING_FULL_SCALE_DATASET_FROM_B1`: `label_K5_a0.5_seed42` **full-scale** (20 file export `client_0..4/train/{X.npy,y.npy,metadata.csv,report.json}`). `W06_B2_B3_support_package.zip` không chứa file dữ liệu full-scale.
  - `RESOURCE_CONSTRAINT`: host RAM hiện `~2.78 GiB` trống so với ước tính `~3.79 GiB` raw arrays (`~4.3–5.3 GiB` peak RSS) cho full-scale; CPU 12-core ước tính `~429.7s/round` (`1.19–5.97h`/run, `10.74–53.71h` cho 9 runs).
  - `MISSING_PROBABILITY_METRICS`: `attack_roc_auc` và `attack_average_precision` chưa có vì `scripts/w06_run_fl_rounds.py` không lưu xác suất dự đoán.
  - `LOCKED_FINAL_TEST`: `--final-test` chưa chạy (bộ scaled loại trừ `global/test`; tập test giữ khóa tới khi chọn checkpoint cuối).
  - `PENDING_OFFICIAL_DECISION`: `configs/w06/experiment_config_w06.json` vẫn `w06-1.0.0-proposed` (Non-IID chính, `batch_size`, `lr`, `min_fit_clients`, `init`).
  - `UPSTREAM_PR_SYNC`: PR `#61` (`aaf4ba1`) nhánh từ trước PR `#62` (`b8499af`), cần đồng bộ trước khi merge vào `main`.
  - `LOCAL_OPTIONAL`: `flwr` chưa cài trong `.venv-w06-py311` (chỉ cần cho chạy Flower network client).
  - `PENDING_EXTERNAL_DEPENDENCY`: GD2 freeze (PR `#53`/`#60`) và official B+C hash contract (Draft v0.2).
