# W06-B2 Blockers & Dependency Status

- **Updated:** `2026-12-24` | **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (base `3fb9ab5`) | **CNN ref:** `aaf4ba1` (PR `#61`) | **`origin/main`:** `b8499af` (PR `#62`)
- **Resolved:**
  - `datetime.UTC` local environment blocker → `.venv-w06-py311` (Python `3.11.9` + `torch==2.6.0+cpu`).
  - `label_K5_a0.5_seed42` **SCALED** dataset → đã nhận qua `W06_scaled_subsample_data.zip` (`SHA256SUMS.txt` `85/85 OK`, `22/22` `.npy` bit-identical), đã chạy xong 3/3 seeds (`12/12` CNN scaled runs đã push tại `3fb9ab5`).
  - `weighted_f1`, `macro_precision`, **`attack_roc_auc`**, **`attack_average_precision`**, **`fnr_*`** → đã tính chính xác từ xác suất dự đoán của 12 `best_global_state.pt` theo đúng `src/w05_a3/metrics.py` (`EXACT_CM_ALL=True`, `loss_diff=0.00e+00`, **`SCALED` validation-only**).
- **Remaining Blockers (chưa hoàn tất full W06):**
  - `WAITING_B1_OFFICIAL_DELIVERY`: `label_K5_a0.5_seed42` **full-scale** đã được B1 (Nguyễn Thế Hiệp) xác nhận sẽ bàn giao tối **24/12/2026** (không hỏi lại, không tự tái tạo cục bộ).
  - `RESOURCE_CONSTRAINT`: host `CPU=12`, RAM trống `2.68–3.33 GiB / 15.21 GiB` (vs `~4.3–5.3 GiB` peak RSS ước tính); `torch==2.6.0+cpu`, `CUDA_AVAILABLE=False`, `nvidia-smi=NOT_FOUND`; thời lượng CPU `10.74–53.71h` cho 9 runs.
  - `RUNNER_CPU_ONLY`: `scripts/w06_run_fl_rounds.py`, `src/integration/fl_e2e_bridge.py`, `models/w06_a2/sequence_models.py` không hỗ trợ GPU (`.to(device)`/`cuda`) hay `num_workers`/`pin_memory`.
  - `NO_MID_RUN_RESUME`: runner không lưu trạng thái để resume giữa chừng (chỉ bỏ qua run đã có `best_round.json`).
  - `LOCKED_FINAL_TEST`: `global/test` có sẵn cục bộ (`2,027,224` dòng) nhưng phải giữ **LOCKED** tới khi chốt checkpoint chính thức (`smoke=false`) & freeze config.
  - `PENDING_OFFICIAL_DECISION`: `configs/w06/experiment_config_w06.json` vẫn `w06-1.0.0-proposed`.
  - `UPSTREAM_PR_SYNC`: PR `#61` (`aaf4ba1`) nhánh từ trước PR `#62` (`b8499af`), cần đồng bộ trước khi merge vào `main`.
  - `LOCAL_OPTIONAL`: `flwr` chưa cài trong `.venv-w06-py311`.
  - `PENDING_EXTERNAL_DEPENDENCY`: GD2 freeze (PR `#53`/`#60`) và official B+C hash contract (Draft v0.2).
