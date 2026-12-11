# GÓI BÀN GIAO P2-W5-A3 CHO A4 (YẾN NHI) & TEAM LEAD / MENTOR

| Thuộc tính | Giá trị |
|---|---|
| **Task ID / Requirement** | `P2-W5-A3` / `REQ-04` |
| **Người gửi (`A3`)** | Nhánh `feature/P2-W05-A3-metrics-v1-and-ablation` |
| **Người nhận** | **A4 (Yến Nhi)** *(cross-check)* & **Team Lead / Mentor** *(chốt quyết định mở)* |
| **Trạng thái hiện tại** | **`PARTIAL_WAITING_FOR_A2_CHECKPOINTS`** *(Phần code, unit tests `15/15 PASS`, bộ khung 3-seed/ablation và kiểm định trên `A2_W04_18F_S42_REAL_100K` đã hoàn tất; chờ `6` tệp `.npz` `23f/22f` từ A2 theo mốc `17/12/2026`)* |

---

## 1. Danh mục Tệp Bàn giao cho A4 (Cross-Check)

- **Metrics v1 CSV & JSON:** `w05_a3/results/metrics_v1.csv`, `w05_a3/results/metrics_v1.json`
- **3-Seed Summary:** `w05_a3/results/three_seed_summary.csv`, `w05_a3/results/three_seed_summary.json`
- **Confusion Matrix (Counts & Normalized):**
  - `w05_a3/results/confusion_matrix/a2_w04_18f_s42_real_100k_confusion_matrix.csv`
  - `w05_a3/results/confusion_matrix/a2_w04_18f_s42_real_100k_confusion_matrix.json`
  - `w05_a3/results/figures/a2_w04_18f_s42_real_100k_cm_counts.png`
  - `w05_a3/results/figures/a2_w04_18f_s42_real_100k_cm_normalized.png`
- **Ablation 23f vs 22f & Compatibility Audit:**
  - `w05_a3/results/ablation_23f_vs_22f_summary.json`
  - `w05_a3/reports/ABLATION_23F_VS_22F.md`
  - `w05_a3/reports/FEATURE_COMPATIBILITY_ISSUES.md`
- **Test Log & Checksum:** `w05_a3/results/test_results.txt` (`15/15 PASS`), `w05_a3/results/a4_handover/a4_handover_index.json`, `w05_a3/results/SHA256SUMS.txt`

### Điểm bất thường & Giới hạn A4 cần lưu ý khi cross-check
1. **`fuzzy` là lớp yếu nhất trên `A2_W04_18F_S42_REAL_100K`:** `Precision = 0.832579`, `Recall = 0.958333` (`FNR = 4.17%`), `37` khung `normal` bị báo nhầm sang `fuzzy`, `44` khung `normal` bị báo nhầm sang `gear`.
2. **Mới có `1` tệp `.npz` thật (`hcrl_frame_18`, `seed=42`, lát cắt `100k`), chưa có `6` tệp `.npz` (`23f/22f × [42,43,44]`).** Các ô thiếu giữ `N/A` / `MISSING_A2_ARTIFACT`, không nội suy.

---

## 2. Tóm tắt Trình Team Lead / Mentor (Các Quyết định Cần Chốt)

1. **Tình trạng Metrics v1 & 3-Seed (`observed` vs `inferred`):**
   - Toàn bộ số liệu đã ghi nhận ở `METRICS_V1.md` là **`observed`** trên `15,002` mẫu test HCRL 100k (`Accuracy = 0.994067`, `Macro-F1 = 0.972996`, `Benign FPR = 0.006560`). Chưa có `Std` vì mới có `1/3` seed.
2. **3 Vấn đề Cần Quyết định / Chỉ đạo:**
   - **Đóng `FC_C1_DATALOADER_18F_ONLY`:** Chốt A2 sẽ lấy đặc trưng `23f/22f` trực tiếp từ `src/preprocessing/feature_extraction.py` (B2) hay C1 mở rộng `w3_c1.py` / `dataloader.py` xuất `23f/22f` để kịp mốc `17/12/2026`.
   - **Khóa chính thức `scaler_policy` (`FC_SCALER_POLICY_STATUS`):** Thống nhất giữa `configs/w04_a3/experiment_config.json` (`fixed_protocol_scaling`) và `configs/w04_a2/mlp_baseline_config.json` (`PENDING_MENTOR`) trước khi train 6 run `23f/22f`.
   - **Dọn tệp cấu hình W03 cũ (`P1-W3-A3/configs/w03_a3/experiment_config.json`):** Xác nhận giữ làm lịch sử hay gắn nhãn deprecated do vẫn chứa `payload_changed_bytes` thay cho `global_iat`.
