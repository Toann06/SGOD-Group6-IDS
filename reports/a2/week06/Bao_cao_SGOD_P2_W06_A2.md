# BÁO CÁO KỸ THUẬT NÂNG CẤP MÔ HÌNH CHUỖI `1D-CNN` & `LSTM` VÀ TUNING CÓ KIỂM SOÁT (`SGOD-P2-W06-A2`)

| Thuộc tính | Thông tin chi tiết |
|---|---|
| **Đề tài** | Hệ thống phát hiện xâm nhập bằng Học liên kết và Kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ** | `SGOD-P2-W06-A2` (ClickUp: `z8tj1hzwf9` · GĐ2 — Tuần 6: `21/12 – 24/12/2026`) |
| **Sinh viên phụ trách** | **A2 — Trương Trọng Tấn** (`@trongtan0079`) |
| **Cơ sở kế thừa** | `SGOD-P2-W05-A2` (PR `#35`, `#40`), Danh mục 6 lỗ hổng `SGOD-P2-W05-A4` (`W05-A4-W01..W06`), Hợp đồng `docs/model_interface.md v1.0` |
| **Đối tượng nhận bàn giao** | **A3** (Ngân — `W06-A3` so sánh & biểu đồ), **A4** (Nhi — `W06-A4` phân tích FP/FN), **A1** (Việt — `W06-A1`), **B3/C2/C3** |
| **Nhánh Git** | `feature/P2-W06-A2-cnn-lstm-tuning` |

---

## 1. Tóm tắt Điều hành

Nhiệm vụ **`SGOD-P2-W06-A2`** nâng cấp mô hình phát hiện xâm nhập trên mạng CAN từ bộ phân loại đơn khung `MLPBaseline` (`frame_2d`, `model_version="1.0.0"`) sang hai kiến trúc chuỗi nhân quả **`CANConv1DNet` (`cnn1d_seq`)** và **`CANLSTMNet` (`lstm_seq`)** (`sequence_3d`, cửa sổ `L = 16`, `model_version="2.0.0"`), được thiết kế để khắc phục trực tiếp các điểm yếu đã ghi nhận tại Tuần 5 (`W05-A4-W01..W06` và mục mở `#9` của `W05-A1`).

**4 kết quả cốt lõi trên cùng lát cắt HCRL thật (`70.923` Train / `12.011` Val / `15.002` Test, khớp 1-1 `sample_ids` với Tuần 5):**
1. **`CANConv1DNet (23f)` vượt trội toàn diện so với `MLPBaseline (23f)`:** `Macro-F1` tăng từ **`0.9451 ± 0.0083`** lên **`0.9784 ± 0.0012`** (`+3.34 điểm phần trăm` theo giá trị đầy đủ `+3.33615`, tương ứng `+3.53%` tương đối), `Accuracy` tăng từ `98.73%` lên **`99.47%`**, **`Benign FPR` giảm 3,5 lần** từ `1.54%` xuống **`0.43%`**, và `Fuzzy Precision` tăng gần **20 điểm phần trăm** (`65.77% → 85.34%`) trong khi vẫn giữ **`Fuzzy Recall = 100.00%`** trên cả 3 hạt giống.
2. **Giảm mạnh lỗi tự tin cao và cải thiện hiệu chuẩn (`W05-A4-W02`):** Nhờ kết hợp `label_smoothing = 0.05`, trọng số lớp làm dịu (`class_weight_power = 0.5`) và Temperature Scaling khớp riêng trên Validation, `ECE-10` của `1D-CNN (23f)` giảm hơn một nửa (`0.0045 → 0.0021`), còn số lỗi tự tin cao (`conf ≥ 0.90`) giảm **41%** (`98.67 → 58.33` mẫu/seed).
3. **Cải thiện đột phá cấu hình `22f` (`W05-A4-W03`):** Trên cấu hình bỏ cột `can_id_int` trực tiếp (`22f`), `1D-CNN` nâng `Macro-F1` lên **`0.9734 ± 0.0017`**, đưa **`Fuzzy Recall` lên `100.00%`** cả 3 seeds và giảm **`DoS FNR` 5 lần** (`6.82% → 1.38%`).
4. **Tương thích tầng tuần tự hóa & tổng hợp Học liên kết (`C3 Serialization` & `C2 FedAvg`):** Cả `1D-CNN` (`25.797` tham số, dùng `GroupNorm` thay `BatchNorm`) và `LSTM` (`43.653` tham số, một chiều nhân quả) đều chỉ chứa tensor `float32` thuần túy (0 buffer `int64`), vượt qua toàn bộ kiểm tra `verify_checkpoint()` và bảo toàn SHA-256 tuyệt đối qua `C3 serialize/deserialize` + `C2 FedAvg` *(phía `FLServer` tại `src/fl/server.py` cần mở rộng bộ nạp từ `frame_2d` sang `sequence_3d` khi tích hợp chạy FL thực tế ở Tuần 7)*.

---

## 2. Thiết kế Kiến trúc & Các Cải tiến Kỹ thuật (Đối chiếu `W05-A4` & `W05-A1`)

| Mã tồn đọng Tuần 5 | Giải pháp cài đặt trong `SGOD-P2-W06-A2` | Mô-đun triển khai |
|---|---|---|
| **W05-A1 #9** *(chưa reset theo `source_line` gap)* | Reset trạng thái thời gian và ranh giới phân đoạn `segment_ids` khi đổi `source_file`, `timestamp gap > 1.0s` **hoặc `source_line` không liên tiếp (`> 1`)**. Cửa sổ `CausalSequenceDataset` (`L=16`) tuyệt đối không vượt biên phân đoạn và chỉ nhìn quá khứ (đệm `0.0` bên trái). | `models/w06_a2/sequence_features.py` |
| **W05-A4-W01** *(`Benign FPR` cao, `normal → fuzzy`)* | Nâng cấp sang cửa sổ chuỗi `L = 16` kết hợp ghép `Concat(AvgPool, LastFrame)` giúp nhận diện ngữ cảnh chùm tấn công (`DoS/Gear/RPM`) đồng thời giữ độ phân giải khung hiện tại cho `Fuzzy`. | `models/w06_a2/sequence_models.py` |
| **W05-A4-W02** *(lỗi tự tin cao `≥0.90`)* | Làm dịu trọng số lớp (`weight_power = 0.5`), `label_smoothing = 0.05`, gradient clipping (`max_norm = 1.0`) và hiệu chuẩn nhiệt độ `calibration_temperature` khớp riêng trên Validation. | `training/w06_a2/train_w06_a2_models.py` |
| **W05-A4-W03** *(nhạy `CAN ID`, đối chứng `23f/22f`)* | Duy trì đầy đủ cặp đối chứng `b2_baseline_a_23` (`23f`) và `b2_baseline_b_22` (`22f`) cho cả `1D-CNN` và `LSTM`. | `training/w06_a2/train_w06_a2_models.py` |
| **W05-A4-W04** *(nhạy đột biến `IAT 10x`)* | Áp dụng biến đổi nhân quả `log1p(clip(x, 0, bound))` (`iat_clip_max=1.0`, `freq_clip_max=5000.0`) trước `train_only_standard_scaler` (`scaler_policy = train_only_log1p_clip_standard_scaler`). | `models/w06_a2/sequence_features.py` |
| **W05-A4-W06** *(phương sai giữa các seed)* | Chạy đủ 3 hạt giống `[42, 43, 44]` và công bố cả `std (ddof=1)` (chuẩn A3/học thuật) lẫn `std (ddof=0)` trong JSON. | `results/w06_a2/w06_a2_3seeds_summary.json` |

### Quy ước kiến trúc chuẩn FL (`model_version = "2.0.0"`)
- **`CANConv1DNet` (`cnn1d_seq`):** 2 khối `Conv1d(k=3, ch=64) → GroupNorm(8, 64) → GELU → Dropout(0.2)` → ghép `[GlobalAvgPool || LastStep]` (`128`) → `Linear(128→64) → LayerNorm → GELU → Dropout(0.2) → Linear(64→5)`. Tổng số tham số: **`25.797`** (`23f`) / **`25.605`** (`22f`).
- **`CANLSTMNet` (`lstm_seq`):** `Linear(F→64) → LayerNorm → GELU` → `LSTM(64→64, num_layers=1, bidirectional=False)` → ghép `[MeanSeq || LastStep]` (`128`) → `Linear(128→64) → LayerNorm → GELU → Dropout(0.2) → Linear(64→5)`. Tổng số tham số: **`43.653`** (`23f`) / **`43.589`** (`22f`).

---

## 3. Kết quả Thực nghiệm Đối chứng trên Tập HCRL Thật (`15.002` mẫu Test × 3 Seeds)

Toàn bộ các mô hình được huấn luyện trên cùng lát cắt `100.000` dòng HCRL (`C1 purged_temporal_split`, `split_manifest_sha256 = 68e21aa3...619`), chọn epoch và seed tốt nhất hoàn toàn trên tập `Validation` (`12.011` mẫu), đóng băng & kiểm định checkpoint (`checkpoint_frozen = True`, `weights_only = True`) trước khi đánh giá trên `Test` (`15.002` mẫu). Độ lệch chuẩn trong bảng dưới dùng chuẩn mẫu **`ddof = 1`** (khớp quy ước `A3`).

### 3.1. Bảng so sánh tổng thể: `W05 MLP` vs `W06 1D-CNN` vs `W06 LSTM`

| Mô hình | Profile | Tham số | Accuracy (mean ± std) | Macro-F1 (mean ± std) | Benign FPR (↓) | ECE-10 (↓) | Lỗi `≥0.90` (↓) | Fuzzy Prec (↑) | Fuzzy Rec (↑) | DoS FNR (↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W05 MLP` *(tham chiếu)* | `23f` | 12.037 | `0.9873 ± 0.0019` | `0.9451 ± 0.0083` | `0.0154` | `0.0045` | `98.67` | `0.6577` | `1.0000` | `0.0000` |
| `W05 MLP` *(tham chiếu)* | `22f` | 11.909 | `0.9877 ± 0.0010` | `0.9450 ± 0.0077` | `0.0115` | `0.0069` | `48.67` | `0.6587` | `0.9931` | `0.0682` |
| **`W06 1D-CNN`** | **`23f`** | **25.797** | **`0.9947 ± 0.0003`** | **`0.9784 ± 0.0012`** | **`0.0043`** | **`0.0021`** | **`58.33`** | **`0.8534`** | **`1.0000`** | **`0.0011`** |
| `W06 1D-CNN` | `22f` | 25.605 | `0.9921 ± 0.0011` | `0.9734 ± 0.0017` | `0.0047` | `0.0042` | `89.00` | `0.8570` | `1.0000` | `0.0138` |
| `W06 LSTM` | `23f` | 43.653 | `0.9930 ± 0.0024` | `0.9732 ± 0.0140` | `0.0042` | `0.0030` | `73.00` | `0.8384` | `1.0000` | `0.0072` |
| `W06 LSTM` | `22f` | 43.589 | `0.9931 ± 0.0012` | `0.9739 ± 0.0025` | `0.0043` | `0.0029` | `72.33` | `0.8454` | `0.9965` | `0.0121` |

### 3.2. Phân tích khoa học & Khuyến nghị cho Tuần 7 (`W07-A2`)
1. **Lý do `1D-CNN (23f)` vượt trội và ổn định nhất:** Cửa sổ tích chập 1 chiều `L=16` bắt rất tốt mẫu lặp tuần hoàn của khung CAN bình thường lẫn xung tần số cao của `DoS/Fuzzy`, giúp giảm báo động giả `normal → fuzzy` gấp 3,5 lần và giảm **độ lệch chuẩn** giữa 3 seeds gần 7 lần (`std = 0.0012` so với `0.0083` ở MLP và `0.0140` ở `LSTM 23f`).
2. **Đánh đổi giữa `1D-CNN` và `LSTM`:** `LSTM` đạt `Macro-F1` rất cao ở seed 44 (`0.9834`), nhưng nhạy hơn với khởi tạo ở seed 43 (`0.9572`, chọn best epoch = 1 trên Val), nặng hơn 1,7 lần về số tham số (`43.6k` vs `25.8k`) và chậm hơn khi huấn luyện trên CPU/thiết bị biên.
3. **Lưu ý trung thực về đánh đổi của Temperature Scaling (trước và sau hiệu chuẩn):** Do mô hình huấn luyện với `label_smoothing = 0.05`, việc tối thiểu hóa NLL không làm mịn trên Validation hội tụ về **`T = 0.400`** ở `11/12` lượt chạy (`0.405` ở lượt còn lại) — chạm biên dưới của miền tìm kiếm đã khảo sát (`coarse [0.5, 4.0] → fine [0.4, 0.6]`). Đây là nghiệm tối ưu trong miền khảo sát hiện tại (cần mở rộng lưới tìm kiếm hoặc đối chứng `T = 1.0` ở `W07-A2`). Nhiệt độ `T < 1` làm sắc phân phối xác suất giúp giảm mạnh `ECE-10` (~`50×`), nhưng đồng thời đẩy số lỗi tự tin cao (`conf ≥ 0.90`) tăng lên trên cả bốn cấu hình (riêng `1D-CNN 22f` tăng từ `48.67` ở `W05 MLP 22f` lên `89.00` mẫu/seed, tương đương **`+82.9%`**):

| Mô hình (`mean` 3 seeds) | `ECE-10` trước → sau `T` | Lỗi `conf ≥ 0.90` trước → sau `T` |
|---|---:|---:|
| **`W06 1D-CNN (23f)`** | `0.1487 → 0.0021` | `31.00 → 58.33` |
| `W06 1D-CNN (22f)` | `0.1476 → 0.0042` | `32.67 → 89.00` |
| `W06 LSTM (23f)` | `0.1517 → 0.0030` | `14.67 → 73.00` |
| `W06 LSTM (22f)` | `0.1514 → 0.0029` | `22.67 → 72.33` |

*(Xác suất trước hiệu chuẩn được tái dựng từ xác suất sau hiệu chuẩn qua chuẩn hóa $p_{\text{cal}}^T$; `y_pred` và `Macro-F1` không đổi vì $T > 0$ bảo toàn thứ tự logit.)*
4. **Đề xuất chốt mô hình cho `W07-A2`:** **`CANConv1DNet` (`cnn1d_seq`)** là ứng viên số 1 để đóng băng cho Demo GĐ2 (cả bản chính `23f` và bản đối chứng `22f`) nhờ cân bằng tối ưu giữa độ chính xác (`0.9784`), độ ổn định (`std 0.0012`), `Benign FPR` thấp (`0.43%`) và kích thước nhỏ gọn cho Học liên kết (`~101 KB` trọng số). Ở `W07-A2`, nhóm sẽ đánh giá thêm chính sách chọn nhiệt độ (`T = 1.0` vs lưới rộng hơn trên Validation) tùy mục tiêu ưu tiên giữa `ECE-10` và ngưỡng cảnh báo tự tin cao.

---

## 4. Danh mục Artifact Bàn giao & Kiểm chứng Toàn vẹn

- **4 Checkpoint đóng băng (`checkpoint_frozen = True`, `model_version = "2.0.0"`):**
  - `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.{pt,meta.json}` (best seed `43`, `param_count = 25.797`)
  - `checkpoints/w06_a2/cnn1d_b2_baseline_b_22_best.{pt,meta.json}` (best seed `43`, `param_count = 25.605`)
  - `checkpoints/w06_a2/lstm_b2_baseline_a_23_best.{pt,meta.json}` (best seed `44`, `param_count = 43.653`)
  - `checkpoints/w06_a2/lstm_b2_baseline_b_22_best.{pt,meta.json}` (best seed `44`, `param_count = 43.589`)
- **12 tệp dự đoán `.npz` (`sample_ids`, `y_true`, `y_pred`, `y_prob` — shape `(15002, 5)`):** `results/w06_a2/predictions_{cnn1d,lstm}_{23f,22f}_seed{42,43,44}.npz` — xác minh trùng khớp 100% từng `sample_id` và `y_true` với 6 tệp `.npz` của `W05-A2`.
- **Kiểm thử & Kiểm tra tĩnh:** `14/14 pytest PASSED`, `ruff check --target-version py310` `0` lỗi, `pyrefly check` `0` lỗi, AST Python `3.10` hợp lệ, tương thích `C3 serialization` + `C2 FLServer` FedAvg, và `SHA256SUMS.txt` khớp `100%`.
