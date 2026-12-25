# BÁO CÁO TỔNG HỢP CHỈ SỐ, ĐỒ THỊ VÀ DIỄN GIẢI GIAI ĐOẠN 2 (`SGOD-P2-W07-A3`)

- **Nhiệm vụ:** `SGOD-P2-W07-A3` — Tổng hợp Accuracy/Precision/Recall/F1, đồ thị và diễn giải phục vụ Demo GĐ2
- **Người thực hiện (Owner):** Nguyễn Thị Trúc Ngân (`A3` · `@trucngan1612`)
- **Người rà soát đề xuất (Reviewer):** Trương Trọng Tấn (`A2` · `@trongtan0079`)
- **Yêu cầu liên quan:** `REQ-04` · **Mốc dữ liệu tổng hợp:** `25/12/2026`
- **Trạng thái tổng hợp:** `PHASE2_METRICS_READY_WITH_PENDING_FULL_SCALE_CNN_FL`

---

## 1. Tóm tắt điều hành (Executive Summary)

Báo cáo này tổng hợp thống nhất toàn bộ kết quả định lượng đã được xác minh của Giai đoạn 2 (`W05–W07`) từ các nguồn gốc trong kho mã nguồn `SGOD-Group6-IDS`, đồng thời phân tách minh bạch giữa **3 tầng bằng chứng**:

1. **Tầng 1 — Đánh giá IDS tập trung chuẩn hóa (`W05–W06`, 3 seeds `[42, 43, 44]`, Test `15,002` mẫu, `ddof=1`):** 6 cấu hình (`MLP`, `1D-CNN`, `LSTM` × `23f`/`22f`) đã hoàn tất 100% (`PR #49`, `PR #51`). Ứng viên chính **`1D-CNN 23f`** đạt **Accuracy `99.47%`**, **Macro-Precision `96.57%`**, **Macro-Recall `99.35%`**, **Macro-F1 `97.84%` (`±0.12%`)** và **Benign FPR `0.43%`** — chênh lệch **`+3.34` điểm phần trăm Macro-F1** so với `MLP 23f` (`94.51%`) và giảm **`71.8%` tỷ lệ cảnh báo giả**.
2. **Tầng 2 — Sẵn sàng Demo GĐ2 (`W07-A2`, `PR #60`):** `1D-CNN 23f` có kích thước truyền tải `C3` chỉ **`101.89 KiB`** (`25,797` tham số), suy luận CPU `batch=256` đạt **`2.199 ms/lô`** (`0.0086 ms/khung`); Macro-F1 sạch `97.94%`, giảm về `89.28%` khi giả mạo CAN ID 11-bit (`750` khung, seed 42).
3. **Tầng 3 — Hội tụ Học liên kết (FL) đa vòng:**
   - **Đã xác minh (`SCALED 2% PRELIM`, `W06-B3` `PR #59`, `MLP 23f`, `2% Train / 10% Validation`, Test chưa sử dụng, `ddof=0`):** Trong `12` lượt chạy thuộc `4` kịch bản IID và Non-IID, hệ thống ghi nhận tổng cộng `0` vòng lỗi và `0` cập nhật bị từ chối (trung bình `0.00` vòng lỗi và `0.00` cập nhật bị từ chối mỗi lượt). Macro-F1 tăng từ `95.38%` (Round 0) lên **`98.17%–98.75%`** ở vòng tốt nhất.
   - **Đang chờ thượng nguồn (`PENDING_W06_B2_FULL_SCALE`):** Theo `PR #50` (`NEXT_ACTION.md`, commit `6621e42`), lượt IID seed 42 ban đầu chỉ giữ làm bằng chứng chẩn đoán (*diagnostic*), và khi `Option 4` được phê duyệt sẽ chạy lại đủ **`9` lượt full-scale `1D-CNN` FL chính thức (`3` kịch bản × `3` seeds)**. Báo cáo giữ nguyên trạng thái chờ, **không tự nội suy hay điền số liệu giả lập**.

---

## 2. Tổng hợp Accuracy, Precision, Recall, F1 và Tỷ lệ lỗi (Tập trung — 3 seeds)

Toàn bộ 6 cấu hình được đánh giá trên cùng tập Test HCRL 100k (`N = 15,002` mẫu, `purged split`, `ddof = 1`, nguồn `results/w06_a3/model_comparison_summary.csv`):

| Cấu hình | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) | Weighted-F1 (%) | Benign FPR (%) | FNR DoS (%) | FNR Fuzzy (%) | FNR Gear (%) | FNR RPM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP 23f (W05) | 98.73 ± 0.19 | 90.85 ± 1.17 | 99.69 ± 0.05 | 94.51 ± 0.83 | 98.81 ± 0.16 | 1.54 | 0.00 | 0.00 | 0.00 | 0.00 |
| MLP 22f (W05) | 98.77 ± 0.10 | 92.22 ± 1.66 | 98.27 ± 0.77 | 94.50 ± 0.77 | 98.83 ± 0.07 | 1.15 | 6.82 | 0.69 | 0.00 | 0.00 |
| **1D-CNN 23f (Demo)** | 99.47 ± 0.03 | 96.57 ± 0.16 | 99.35 ± 0.06 | 97.84 ± 0.12 | 99.48 ± 0.02 | 0.43 | 0.11 | 0.00 | 1.50 | 1.21 |
| 1D-CNN 22f (W06) | 99.21 ± 0.11 | 96.40 ± 0.72 | 98.52 ± 0.54 | 97.34 ± 0.17 | 99.22 ± 0.12 | 0.47 | 1.38 | 0.00 | 3.20 | 2.35 |
| LSTM 23f (W06) | 99.30 ± 0.24 | 96.30 ± 2.45 | 98.74 ± 0.21 | 97.32 ± 1.40 | 99.32 ± 0.22 | 0.42 | 0.72 | 0.00 | 3.44 | 1.71 |
| LSTM 22f (W06) | 99.31 ± 0.12 | 96.33 ± 0.29 | 98.71 ± 0.58 | 97.39 ± 0.25 | 99.32 ± 0.12 | 0.43 | 1.21 | 0.35 | 3.51 | 0.95 |

![So sánh Accuracy, Precision, Recall, Macro-F1 6 cấu hình](../../../results/w07_a3/figures/fig1_centralized_metrics_comparison.png)

![So sánh Benign FPR và FNR từng lớp tấn công](../../../results/w07_a3/figures/fig2_fpr_and_per_class_fnr.png)

### Diễn giải kỹ thuật (Tầng 1)
- **Cấu hình dẫn đầu tập trung:** `1D-CNN 23f (Demo)` đạt Macro-F1 trung bình `97.84%`. Riêng ứng viên Demo chính **`1D-CNN 23f`** đạt Macro-F1 **`97.84%` (`std = 0.12%`**, nhỏ hơn khoảng `11.4` lần so với `LSTM 23f` có `std = 1.40%`) và giảm `Benign FPR` từ `1.54%` (`MLP 23f`) xuống `0.43%`.
- **Lưu ý diễn giải khoa học:** Chênh lệch `+3.34` điểm phần trăm Macro-F1 giữa `1D-CNN 23f` và `MLP 23f` phản ánh hiệu quả tổng hợp của toàn bộ cấu hình chuỗi nhân quả (`L=16`, `log1p_clip`, `1D-CNN`, weighted CE + label smoothing), không quy riêng cho kiến trúc CNN.
- **Ý nghĩa ablation `23f` vs `22f`:** Khi loại bỏ trực tiếp cột `can_id_int` (`22f`), `1D-CNN 22f` đạt `97.34%` Macro-F1 (chênh `-0.50` điểm phần trăm so với `23f`). Tuy nhiên, do `22f` trong `models/w06_a2/sequence_features.py` vẫn giữ các đặc trưng thời gian tính theo nhóm CAN ID gián tiếp, kết quả này chứng minh hiệu năng duy trì cao khi bỏ trực tiếp `can_id_int` chứ chưa đủ cơ sở kết luận mô hình độc lập hoàn toàn với thông tin CAN ID.

---

## 3. Hiệu năng triển khai, Hiệu chuẩn & Kiểm thử Nhiễu Demo (`W07-A2`)

| Ứng viên | Vai trò | Kiểu đầu vào | Số tham số | Gói C3 (KiB) | CPU batch=256 (ms) | Tương thích C3/C2 |
|---|---|---|---:|---:|---:|---|
| 1D-CNN 23f | `PRIMARY_DEMO_CANDIDATE` | `sequence_3d` | 25,797 | 101.89 | 2.199 (0.0086/khung) | `PASS` |
| 1D-CNN 22f | `ABLATION_DEMO_CANDIDATE` | `sequence_3d` | 25,605 | 101.14 | 2.330 (0.0091/khung) | `PASS` |
| MLP 23f | `FALLBACK_BASELINE` | `frame_2d` | 12,037 | 47.85 | 0.292 (0.0011/khung) | `PASS` |

![Hiệu chuẩn xác suất và Stress Test nhiễu đầu vào](../../../results/w07_a3/figures/fig3_demo_calibration_and_stress.png)

### Diễn giải kỹ thuật (Tầng 2)
- **Đánh đổi hiệu chuẩn (`Temperature Scaling`):** Trên `1D-CNN 23f`, chuyển từ `T=1.00` sang `T=0.40` (chính sách đóng băng xác định trước từ W06; kết quả Test dùng để hậu kiểm) giảm mạnh `Test ECE-10` từ **`15.02%` xuống `0.19%`**, nhưng làm tăng số lỗi tự tin cao (`>= 0,90`) từ **`31` lên `55`** (giữ nguyên Test Macro-F1 `97.94%` vì phép chia nhiệt độ bảo toàn `argmax`). Nghiệm tối ưu NLL trên Validation (`T=0.35`) không chạm biên của khoảng tìm kiếm `[0.15, 2.00]` và có `Test ECE-10` là `0.36%`.
- **Độ bền trước nhiễu đầu vào (`750` khung nhiễu, 5% tập Test, seed 42):** Với nhiễu payload `±1` và `±5` theo thứ tự, tỷ lệ đảo nhãn trên `23f` là `0.00%` và `0.00%`, trên `22f` là `0.00%` và `0.00%`. Với `IAT ×5` và `IAT ×10`, tỷ lệ đảo nhãn trên `1D-CNN 23f` là `0.03%` và `0.15%`. Điểm nhạy cảm nhất là **giả mạo CAN ID ngẫu nhiên 11-bit** (`Macro-F1` giảm từ `97.94% → 89.28%` trên `23f` và `97.36% → 89.96%` trên `22f`).

---

## 4. Tổng hợp Hội tụ Học liên kết (FL) — `IID` vs `Non-IID`

### 4.1. Kết quả đã xác minh: `SCALED 2% PRELIM` (`W06-B3` `PR #59`, `MLP 23f`, 3 seeds)

*Phạm vi đánh giá: `2% Train`, `10% Validation`, tập `Test` chưa được sử dụng, độ lệch chuẩn `ddof = 0` theo `scripts/w06_summarize_fl.py` — không so sánh trực tiếp với bảng tập trung Test `ddof = 1` ở Mục 2.*

| Kịch bản FL (`K=5`) | Số vòng TB | Vòng tốt nhất TB | Macro-F1 R0 (%) | Macro-F1 Best (%) (`ddof=0`) | Tăng trưởng (pp) | Accuracy Best (%) | FPR Best (%) | Lỗi / Từ chối (TB mỗi lượt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IID (K=5) (`iid_K5_seed42`) | 30.3 | 25.3 | 95.38 | 98.69 ± 0.14 | +3.31 | 99.51 | 0.53 | 0 / 0 |
| Non-IID NSIID (a=0.1) (`label_K5_a0.1_nsiid_seed42`) | 27.3 | 22.3 | 95.38 | 98.75 ± 0.08 | +3.38 | 99.54 | 0.47 | 0 / 0 |
| Non-IID NSIID (a=0.5) (`label_K5_a0.5_nsiid_seed42`) | 22.0 | 17.0 | 95.38 | 98.17 ± 0.15 | +2.79 | 99.33 | 0.72 | 0 / 0 |
| Dirichlet Pure (a=0.5) (`label_K5_a0.5_seed42`) | 30.3 | 25.3 | 95.38 | 98.38 ± 0.17 | +3.00 | 99.41 | 0.63 | 0 / 0 |

![Hội tụ FL đa vòng IID vs Non-IID (Scaled 2% Prelim)](../../../results/w07_a3/figures/fig4_fl_scaled_iid_vs_noniid.png)

### 4.2. Kết quả `Full-Scale 1D-CNN FL` (`W06-B2` `PR #50` — Đang chờ cập nhật)

| Hạng mục | Trạng thái tại `25/12/2026` | Ghi chú kỹ thuật & Phụ thuộc |
|---|---|---|
| `12 runs CNN scaled` (`W06-B2` `PR #50`) | `UPSTREAM_OPEN_PR` | Đã đẩy lên `PR #50`, chờ hợp nhất cùng `#61` (`FLServer` CNN) |
| `9 lượt full-scale 1D-CNN FL chính thức` (`3` kịch bản × `3` seeds, `W06-B2`) | **`PENDING_W06_B2_FULL_SCALE`** | Lượt IID seed 42 đầu tiên chỉ giữ làm bằng chứng chẩn đoán (*diagnostic* — tụt Macro-F1 do phân mảnh `source_line`); chờ phê duyệt `Option 4` để chạy đủ `9` lượt chính thức |
| `W07-C2` Benchmark tích hợp (`PR #65`) | `UPSTREAM_OPEN_PR` | Mới mở `25/12/2026`, chờ kiểm chứng tích hợp cuối |

---

## 5. Giới hạn & Khuyến nghị chốt Demo GĐ2

1. **Không đánh đồng kết quả `SCALED 2% PRELIM` (`MLP 23f`, `Val 10%`, `ddof=0`) với kết quả `Full-Scale 1D-CNN FL`:** Khi trình bày Demo GĐ2, cần tách rõ bảng tập trung (`1D-CNN 23f`, Test `15.002` mẫu, `ddof=1`), bảng FL sơ bộ thu gọn (`MLP 23f`), và bổ sung bảng `9` lượt `Full-Scale 1D-CNN FL` ngay khi `W06-B2` hoàn tất.
2. **Vấn đề phân mảnh chuỗi `1D-CNN` trong FL:** Bằng chứng chẩn đoán của `W06-B2` (`PR #50`) cho thấy chia `IID` theo từng khung rời rạc làm ngắt quãng `source_line`, khiến khoảng `80,06%` cửa sổ `L=16` bị reset còn `1` khung thực (`0%` đủ 16 khung), kéo Macro-F1 tụt mạnh qua các vòng FL. Báo cáo Demo cần nêu rõ giả định tiền xử lý chuỗi của `Option 4` hoặc khuyến nghị chia phân vùng theo đoạn thời gian liên tục (*block-level partitioning*) cho GĐ3–GĐ4.
3. **Khả năng tái lập:** Toàn bộ bảng CSV (`w07_a3_centralized_metrics_summary.csv`, `w07_a3_demo_calibration_summary.csv`, `w07_a3_demo_stress_summary.csv`, `w07_a3_fl_scaled_convergence_summary.csv`), JSON và 4 biểu đồ PNG được sinh tự động bằng lệnh `python scripts/w07_a3/run_w07_a3_phase2_metrics.py` (hoặc `python -m scripts.w07_a3.run_w07_a3_phase2_metrics`) và khóa toàn vẹn trong `results/w07_a3/SHA256SUMS.txt`.
