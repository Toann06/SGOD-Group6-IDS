# W06-B2 Session Log

- **2026-12-24 (Member Confirmation):** Commit/push `782968d` (4 file checkpoint W06).
- **2026-12-24 (CNN Scaled 12/12 Runs + Deliverables):** Commit/push `3fb9ab5` (18 file: 8 docs/checkpoints + 10 artifacts nhẹ `results/federated/week06/cnn_scaled/`) lên PR `#50`.
- **2026-12-24 (A3 Validation Metrics, Final-Test Gate & Full-Scale Plan):**
  - Chạy inference trên 12 checkpoint `best_global_state.pt` đã lưu (không retrain) bằng code `aaf4ba1` + `src/w05_a3/metrics.py::compute_classification_metrics` (`global/val` `191,377` dòng, `39,866` segments, `62.89s`).
  - Xác minh tuyệt đối: `EXACT_CM_ALL=True` (`12/12`), `loss_diff=0.00e+00`.
  - Tạo 3 file mới (không ghi đè artifact cũ): `full_metrics_12runs.json`, `fl_runs_scaled_with_auc_ap.csv`, `fl_comparison_scaled_with_auc_ap.csv` (`SCALED`, validation-only).
  - Xác nhận `global/test` tồn tại cục bộ (`2,027,224` dòng) nhưng giao thức bắt buộc giữ **LOCKED** tới khi freeze config & chọn checkpoint cuối (`smoke=false`).
  - Ghi nhận xác nhận từ B1 (Nguyễn Thế Hiệp): bàn giao full-scale `label_K5_a0.5_seed42` trong tối 24/12/2026 (không hỏi lại, không tự sinh cục bộ).
  - Kiểm toán GPU trong code `aaf4ba1`: **100% CPU-only** (zero `cuda`/`.to(device)`/`num_workers`/`pin_memory`); đo chính xác dung lượng các ZIP/extracted (`iid`: `123.14 MiB`/`1.33 GiB`, `nsiid`: `122.20 MiB`/`1.33 GiB`, `time`: `107.31 MiB`/`1.33 GiB`, `val_test`: `42.20 MiB`/`0.54 GiB`) và tài nguyên host (`CPU=12`, `RAM_AVAIL=2.68–3.33 GiB`, `DISK_D_FREE=69.76 GiB`).
  - Lập kế hoạch thực thi & phục hồi ở mức run cho Local CPU và Google Colab trong `NEXT_ACTION.md` / `CHECKPOINT.json`.
