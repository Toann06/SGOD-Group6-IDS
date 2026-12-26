# W06-B2 Blockers

- **Đã giải quyết (`RESOLVED`):**
  - `CRITICAL_SEQUENCE_PARTITION_MISMATCH`: đã xử lý bằng Option 4 (`val_macro_f1` tăng từ `0.5824` lên `0.9994–0.9997` trên 9/9 lượt chạy full-scale).
  - Bổ sung đầy đủ chỉ số A3 (`weighted_f1`, `precision_macro`, `attack_roc_auc`, `attack_average_precision`, `fnr_*`) cho 9/9 runs (`cm_exact_match = True`).
- **Còn chờ cổng phê duyệt (`GATED`):**
  - `PENDING_OFFICIAL_CONFIG_LOCK`: `configs/w06/experiment_config_w06.json` vẫn giữ nhãn `w06-1.0.0-proposed`.
  - `LOCKED_GATE`: `global/test` và `--final-test` chưa được phép chạy.
  - `PENDING_GIT_APPROVAL`: Chưa stage/commit/push kết quả 9/9 Option 4 và code Option 4 lên GitHub (chờ user duyệt).
