# ClickUp Report Draft — SGOD-P2-W06-B2 (REQ-05)

- **Trạng thái:** 12/12 Scaled + 9/9 Full-Scale Option 4 CNN FL Runs Completed & Verified (`global/test` LOCKED)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` | **PR:** `#50`
- **Đã hoàn thành:**
  1. Kiểm toán phân bố 5 lớp trên 8 kịch bản B1 (`9,777,415` dòng train/kịch bản, 0 sai lệch `n_k`).
  2. Hoàn tất **12/12 CNN scaled runs** (`results/federated/week06/cnn_scaled/`).
  3. Khắc phục thành công lỗi `CRITICAL_SEQUENCE_PARTITION_MISMATCH` (`0.9918 -> 0.5824`) bằng **Option 4** (dựng cửa sổ nhân quả `L=16` trước khi chia Client trên luồng Train liên tục; kiểm thử: **8 passed** Option 4 + FL E2E, **10 passed** `tests/w06`, **263 passed** regression).
  4. Hoàn tất **9/9 lượt chạy full-scale Option 4 `1D-CNN 23f`** (`3` kịch bản × `3` seeds `42/43/44`, `226` rounds tổng, `24.23h`, `0` vòng lỗi, `0` cập nhật bị từ chối; `global/val = 1,912,480` dòng):
     - `iid_K5_seed42`: `macro_f1=0.999650±0.000068`, `weighted_f1=0.999895`, `attack_roc_auc=0.999999`, `fpr=0.000102`
     - `label_K5_a0.5_nsiid_seed42`: `macro_f1=0.999373±0.000354`, `weighted_f1=0.999810`, `attack_roc_auc=0.999998`, `fpr=0.000195`
     - `label_K5_a0.5_seed42` (pure Dirichlet): `macro_f1=0.999584±0.000019`, `weighted_f1=0.999877`, `attack_roc_auc=0.999998`, `fpr=0.000109`
  5. Tổng hợp đầy đủ chỉ số A3 (`weighted_f1`, `precision_macro`, `attack_roc_auc`, `attack_average_precision`, `fnr_*`), đồ thị và bảng nhẹ tại `results/federated/week06/cnn_full_option4/` (~460 KB, không có `.pt`/`.npy`/raw log).
- **Còn chờ cổng phê duyệt:** Commit/push bộ kết quả 9/9 Option 4 lên PR `#50`, khóa official config (`w06-1.0.0-proposed`), và giữ `global/test` (`--final-test`) LOCKED cho đến khi được phê duyệt.
