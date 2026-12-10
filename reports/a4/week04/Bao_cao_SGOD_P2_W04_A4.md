# BÁO CÁO KỸ THUẬT: KIỂM THỬ BIÊN ĐẦU VÀO VÀ ĐÁNH GIÁ ĐỘ TIN CẬY DỰ ĐOÁN MLP NGUYÊN MẪU (SGOD-P2-W04-A4)

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Tên đề tài chính thức** | Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán *(SGOD FL-BC-IDS)* |
| **Đơn vị & Nhóm thực hiện** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6 |
| **Mã nhiệm vụ & Giai đoạn** | `SGOD-P2-W04-A4` · Giai đoạn 2 – Tuần 4 (`07/12/2026 – 13/12/2026`, phiên bản `v1.0`) |
| **Nội dung / Phạm vi** | Bộ kiểm thử biên đầu vào mô hình (`30/30` kiểm thử tự động), kiểm định trực tiếp `MLPBaseline` (`A2 commit 4050e6a`) và đánh giá hiệu chuẩn / lỗi tự tin cao trên `15.002` mẫu HCRL thật |
| **Tác giả** | **Nguyễn Quốc Việt** *(Vị trí A4 – Kiểm thử biên, phát hiện bất thường và độ tin cậy mô hình IDS)* |

---

## 1. Mục tiêu và Phạm vi Kiểm định (`P2-W4-A4`)

Nhiệm vụ `P2-W4-A4` triển khai lớp phòng vệ độc lập (`src/w04_a4/audit.py`) và kịch bản kiểm định tự động (`scripts/w04_a4/run_audit.py`) nhằm:

1. Mở rộng bộ kiểm thử biên trên đầu vào mô hình (`NaN`, `+Inf`, `-Inf`, giá trị ngoài miền `CAN ID / DLC / payload byte`, sai thứ tự cột `feature_order`, sai `dtype` / hình dạng, nhãn ngoài miền `[0, 4]` và **tính nhất quán `DLC ↔ payload_mask / đệm byte`**).
2. Thăm dò trực tiếp (`direct_model_probes`) đối với nguyên mẫu `MLPBaseline` (`A2`) để nhận diện rõ ranh giới những lỗi mô hình tự chặn so với những lỗi bắt buộc phải chặn tại lớp `DataLoader` / `A4 guard`.
3. Đánh giá sơ bộ độ tin cậy và độ hiệu chuẩn xác suất (`ECE-10`, `Brier Score`, số lỗi tự tin cao `confidence ≥ 0,9`) trên đầu ra `real_hcrl_100k_test_predictions.npz` (`15.002` mẫu Kiểm thử thật của `A2`).

---

## 2. Kết quả Kiểm thử Biên Tự động (`30/30 PASSED`)

Toàn bộ `30` kiểm thử đơn vị trong `tests/w04_a4/test_w04_a4_audit.py` đạt **`100% PASSED`** (`pyrefly 0 errors`, `ruff All checks passed`):

| Nhóm kiểm thử | Số lượng | Nội dung kiểm định cốt lõi | Trạng thái |
|---|---:|---|---|
| Hợp đồng hình dạng, kiểu & thứ tự cột (`validate`) | `10` | `float32`, 2D `(B, 18)`, batch rỗng `(0, 18)`, sai chiều `17`, rank 3D, hoán vị/thiếu `feature_order`, nhãn `int64` `[0..4]` | **Đã xác minh** |
| Biên số học & miền giá trị (`validate`) | `12` | `NaN`, `+Inf`, `-Inf`, `can_id_int > 2047`, `dlc > 8`, `data_i > 255`, giá trị âm, `mask ∉ {0, 1}`, miền `fixed_scaled > 1.0`, domain lạ | **Đã xác minh** |
| Nhất quán `DLC ↔ payload_mask` (`validate`) | `3` | Hợp lệ `dlc = 4`, thiếu `mask = 1` trong `DLC`, byte đệm khác `0` ngoài `DLC` | **Đã xác minh** |
| Suy luận có bảo vệ (`predict_checked`) | `2` | Xác suất sau `softmax` tổng bằng `1,0`; từ chối `logits` chứa `NaN` | **Đã xác minh** |
| Độ tin cậy dự đoán (`reliability`) | `3` | Tính `ECE-10`, `Brier`, lỗi tự tin cao; chặn `p` chứa `NaN` và lệch `pred != argmax(p)` | **Đã xác minh** |

---

## 3. Kết quả Thăm dò Trực tiếp `MLPBaseline` (`direct_model_probes`)

Kiểm định trên checkpoint thật `checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.pt` (`verify_checkpoint(..., require_frozen=True, verify_sha256=True)` đạt **Đã xác minh**, `synthetic_repeat_exact = True`):

| Tình huống thăm dò trực tiếp `model(x)` | Phản ứng của `MLPBaseline` gốc | Phản ứng của `A4 validate()` | Khuyến nghị kỹ thuật |
|---|---|---|---|
| `nan` (`x[0,0] = NaN`) | **REJECTED** | **REJECTED** | **Đã kiểm soát** ở cả hai lớp |
| `inf` (`x[0,0] = +Inf`) | **REJECTED** | **REJECTED** | **Đã kiểm soát** ở cả hai lớp |
| `wrong_feature_dim` (`shape (3, 17)`) | **REJECTED** | **REJECTED** | **Đã kiểm soát** ở cả hai lớp |
| `float64` (`dtype = torch.float64`) | **ACCEPTED** *(tự ép sang `float32`)* | **REJECTED** | **Cần xử lý** qua lớp guard `A4` / `C1` trước khi gọi `model()` |
| `empty_batch` (`shape (0, 18)`) | **ACCEPTED** | **REJECTED** | **Cần xử lý** tại `DataLoader` / `A4 guard` (`B >= 1`) |
| `range_dlc_9` (`dlc = 9`) | **ACCEPTED** | **REJECTED** | **Cần xử lý** tại tầng tiền xử lý `C1/B2` và `A4 guard` |
| `dlc_mask_mismatch` (`dlc = 4, mask = 0`) | **ACCEPTED** | **REJECTED** | **Cần xử lý** tại tầng tiền xử lý `C1/B2` và `A4 guard` |

---

## 4. Đánh giá Độ tin cậy Dự đoán trên `15.002` Mẫu HCRL Thật (`results/w04_a4/audit.json`)

| Chỉ số độ tin cậy | Giá trị đo được | Nhận xét kỹ thuật |
|---|---:|---|
| Số mẫu Kiểm thử (`n`) | `15.002` | Đủ cả `5` lớp (`normal`, `dos`, `fuzzy`, `gear`, `rpm`) |
| Độ chính xác (`Accuracy`) | `0.994067` (`99,41%`) | Khớp 100% số liệu `A2` và `A3` |
| Tổng số mẫu dự đoán sai (`errors`) | `89` | Phân bố chính xác: `normal → gear (44)`, `normal → fuzzy (37)`, `fuzzy → normal (7)`, `fuzzy → gear (1)` (`44 + 37 + 7 + 1 = 89`) |
| Độ tin cậy trung bình (`mean_confidence`) | `0.994208` | Xấp xỉ rất sát `Accuracy` (`0,9941`) |
| Sai số hiệu chuẩn **`ECE-10`** | **`0.001186`** | Mức hiệu chuẩn tốt trên lát cắt `100k` |
| **`Brier Score`** | **`0.010260`** | Sai số bình phương xác suất thấp |
| **Lỗi tự tin cao (`confidence ≥ 0,9`)** | **`46 / 89` (`51,7%` tổng lỗi)** | **Cần lưu ý ở Tuần 5–6:** hơn một nửa lỗi xảy ra với độ tin cậy cao, đặc biệt trên lớp `fuzzy` (`Recall = 95,83%`, `FNR = 4,17%`) |

---

## 5. Giới hạn Trung thực và Hướng Khắc phục Tuần 5

1. **Phạm vi dữ liệu:** Kết quả hiệu chuẩn dựa trên tệp `real_hcrl_100k_test_predictions.npz` (`100.000` dòng HCRL liên tục) do `A2` bàn giao, chưa chạy suy luận độc lập trên toàn bộ `13,99` triệu dòng.
2. **Đồng bộ `scaler_policy`:** Trường `scaler_policy` trong metadata checkpoint hiện vẫn giữ `PENDING_MENTOR`; cần khóa thống nhất trước khi chuyển sang `CFG-A` (Học liên kết Non-IID) ở Tuần 5.
3. **Hướng mở rộng Tuần 5 (`P2-W5-A4`):** Bổ sung kiểm thử nhiễu biên (*robustness*) cho cả cặp đối chứng `b2_baseline_a_23` so với `b2_baseline_b_22` và theo dõi tỷ lệ lỗi tự tin cao trên lớp `fuzzy`.
