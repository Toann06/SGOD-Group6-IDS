# ClickUp Report Draft — SGOD-P2-W06-B2 (REQ-05)

- **Trạng thái:** 12/12 CNN Scaled Runs Completed & Verified (`SCALED` — chưa phải full-scale official)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` | **PR:** `#50`
- **Đã hoàn thành:**
  1. Kiểm toán phân bố 5 lớp trên 8 kịch bản B1 (`9,777,415` dòng train/kịch bản, 0 sai lệch `n_k`).
  2. Xác minh gói `W06_scaled_subsample_data.zip` (`SHA256 85/85 OK`, `22/22` `.npy` bit-identical) và hoàn tất **12/12 runs CNN 23f scaled** (`aaf4ba1`, 3 seeds `42/43/44`, `110` rounds, `550/550` updates accepted, `mock=0`):
     - `iid_K5_seed42`: `macro_f1=0.9909±0.0005`, `weighted_f1=0.9971±0.0002`
     - `label_K5_a0.5_nsiid_seed42`: `macro_f1=0.9906±0.0004`, `weighted_f1=0.9970±0.0002`
     - `label_K5_a0.5_seed42`: `macro_f1=0.9903±0.0005`, `weighted_f1=0.9969±0.0001` (`w_max=0.4646`)
     - `time_K5_seed42` (`EXPLORATORY`): `macro_f1=0.9860±0.0006`, `weighted_f1=0.9961±0.0002`
  3. Xuất bảng/biểu đồ/metrics nhẹ (~340 KB) tại `results/federated/week06/cnn_scaled/` và ước lượng full-scale CPU (`~429.7s/round`, `10.74–53.71h` cho 9 runs).
  4. Kiểm thử: **7 passed** (W06 + FL E2E), **263 passed** (regression), **65 + 10 passed** (CNN/B3 trên `aaf4ba1`).
- **Còn chờ / hạn chế:** Full-scale `label_K5_a0.5_seed42` (thiếu 20 file từ B1), giải phóng RAM (`~2.78 GiB` trống vs `~4.3–5.3 GiB` peak), `attack_roc_auc`/`attack_average_precision` (cần probs), `--final-test` (chưa chạy), khóa official config (`w06-1.0.0-proposed`).
