# BÁO CÁO PHÂN TÍCH SÂU FP/FN, NHẬN DIỆN THIÊN LỆCH & ĐỐI CHIẾU 6 LỖ HỔNG W05 (`SGOD-P2-W06-A4`)

| Thuộc tính | Thông tin chi tiết |
|---|---|
| **Dự án** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ & ClickUp ID** | `SGOD-P2-W06-A4` (`z8tj1hzwfb`) — Giai đoạn 2, Tuần 6 (`21/12/2026 – 24/12/2026`) |
| **Phụ trách** | **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, QA / Analysis & Testing) |
| **Nhánh Git chuẩn** | `feature/P2-W06-A4-fp-fn-bias-analysis` |
| **Nguồn dữ liệu đầu vào** | **18 tệp dự đoán thật (`observed`)** trên tập Kiểm thử HCRL `15.002` mẫu × 3 hạt giống `[42, 43, 44]`: 6 tệp `MLP` (`W05-A2`) + 12 tệp `1D-CNN / LSTM` (`W06-A2`) |
| **Quy ước độ lệch chuẩn** | **`ddof = 1`** (đồng bộ chuẩn báo cáo `W06-A3` & `W06-A2`; `ddof = 0` được lưu kèm trong JSON để đối chiếu nội bộ với `W05`) |

---

## 1. Tóm tắt Điều hành

Báo cáo `SGOD-P2-W06-A4` kế thừa cổng kiểm định `src/w05_a4/guards.py` (mở rộng sang tensor chuỗi 3D `validate_raw_can_sequence_batch`) và đối chiếu trực tiếp toàn bộ **6 cấu hình mô hình** (`mlp_23f`, `mlp_22f`, `cnn1d_23f`, `cnn1d_22f`, `lstm_23f`, `lstm_22f`) trên cùng tập Kiểm thử HCRL `15.002` mẫu (`observed`, 3 seeds `[42, 43, 44]`):

1. **Nâng cấp `1D-CNN / LSTM` giải quyết vượt trội báo động giả `normal → fuzzy`:** Số khung `normal` bị báo động giả sang `fuzzy` giảm hơn **3 lần**, từ **`101.00`** (`mlp_23f`) xuống **`31.67`** (`cnn1d_23f`, `-68.6%`) và **`30.67`** (`cnn1d_22f`, `-69.7%`); `Benign FPR` giảm từ `1.5415%` xuống **`0.4347%`** (`-71.8%`), còn `Fuzzy Precision` tăng từ `65.77%` lên **`85.34%`** (`+19.57` điểm %).
2. **Giảm mạnh `DoS FNR` trên `22f` nhưng vẫn còn chênh lệch so với `23f`:** Khi loại bỏ trực tiếp cột `can_id_int` trong `22f` *(lưu ý: `22f` không hoàn toàn độc lập `CAN ID` do vẫn giữ các đặc trưng tần suất/thời gian như `can_id_freq_1s`)*, `MLP-22f` bỏ sót tới **`6.82%` (`41.33` khung DoS)**. Nhờ ngữ cảnh chuỗi, `1D-CNN-22f` kéo `DoS FNR` giảm **5×** xuống **`1.38%` (`8.33` khung)** và `LSTM-22f` giảm xuống **`1.21%` (`7.33` khung)** — tuy nhiên vẫn cao gấp **`12.5×`** so với `1D-CNN-23f` (`0.11%`, chỉ `0.67` khung DoS bị sót).
3. **Kết quả đối chiếu 6 lỗ hổng `W05-A4-W01..W06`:** **2/6** được giải quyết rõ rệt (`W01` và `W06` cho `1D-CNN-23f`), **3/6** được giảm nhẹ một phần (`W02`, `W04`, `W05` nhờ mở rộng guard 3D), và **1/6** còn tồn tại đánh đổi đặc thù (`W03`: đánh đổi `DoS FNR` giữa `23f` và `22f`).
4. **Khuyến nghị chốt mô hình Tuần 7 (`W07-A2` Freeze):** **`cnn1d_23f`** là ứng viên tốt nhất để đóng băng cho Demo Giai đoạn 2 nhờ đạt `Macro-F1` cao nhất (`0.978433 ± 0.001234`), ổn định nhất qua 3 seeds (`seed_disagreement_rate = 0.27%`), `Benign FPR = 0.43%`, `Fuzzy Recall = 100%` và `DoS FNR = 0.11%`.

---

## 2. Phân tích Sâu FP/FN trên 6 Cấu hình Mô hình (`observed`, 3 seeds, `ddof = 1`)

Nguồn: `results/w06_a4/fp_fn_per_model_summary.csv` & `results/w06_a4/fp_fn_error_pairs_breakdown.csv`.

| Cấu hình | Macro-F1 (`mean ± std`) | Benign FPR (`mean ± std`) | ECE-10 | Lỗi tự tin cao (`≥0.90`) | FP `normal→fuzzy` | FP `normal→gear` | FN `DoS` (số khung) | `DoS FNR` | Fuzzy Precision | Fuzzy Recall | Lệch 3 seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_23f` | `0.945071 ± 0.008299` | `0.015415 ± 0.002271` | `0.004491` | `98.67` | `101.00` | `38.00` | `0.00` | `0.000000` | `0.657663` | `1.000000` | `0.59%` |
| `mlp_22f` | `0.945002 ± 0.007726` | `0.011528 ± 0.003044` | `0.006945` | `48.67` | `101.33` | `36.00` | **`41.33`** | **`0.068207`** | `0.658709` | `0.993056` | `1.24%` |
| **`cnn1d_23f`** | **`0.978433 ± 0.001234`** | **`0.004347 ± 0.000204`** | **`0.002082`** | `58.33` | `31.67` | `21.33` | `0.67` | `0.001100` | `0.853412` | **`1.000000`** | **`0.27%`** |
| `cnn1d_22f` | `0.973386 ± 0.001661` | `0.004724 ± 0.000689` | `0.004213` | `89.00` | **`30.67`** | `21.67` | `8.33` | `0.013751` | **`0.857002`** | **`1.000000`** | `0.67%` |
| `lstm_23f` | `0.973201 ± 0.014028` | `0.004212 ± 0.003443` | `0.002967` | `73.00` | `34.67` | `15.00` | `4.33` | `0.007151` | `0.838402` | `1.000000` | `0.87%` |
| `lstm_22f` | `0.973912 ± 0.002528` | `0.004293 ± 0.001199` | `0.002910` | `72.33` | `34.33` | **`9.67`** | `7.33` | `0.012101` | `0.845367` | `0.996528` | `0.81%` |

### 2.1. Phân tích trọng tâm 1 — Báo động giả `normal → fuzzy` và `normal → gear`
- Ở Tuần 5 (`MLP` khung đơn), `normal → fuzzy` chiếm tới **`101` khung/lần chạy** (`~53%` tổng số lỗi của `mlp_23f`), làm `Fuzzy Precision` tụt xuống `~65.8%`.
- Khi chuyển sang mô hình chuỗi 3D ở Tuần 6 (`1D-CNN` & `LSTM`), các xung nhiễu đơn khung trong luồng `normal` được làm mượt bởi cửa sổ lân cận, cắt giảm `normal → fuzzy` xuống còn **`30.67 – 34.67` khung** (`-68%` đến `-70%`) và `normal → gear` xuống **`9.67 – 21.67` khung**.
- Tuy nhiên, trên các hạt giống tốt nhất (`best seeds`) của cả 3 kiến trúc (`MLP`, `1D-CNN`, `LSTM`), vẫn có **`17` mẫu bị sai đồng thời ở `23f`** (chủ yếu là **`normal → gear`: `14/17` = `82.35%`**, kèm `2` mẫu `normal → fuzzy` và `1` mẫu `normal → dos`) và **`10` mẫu ở `22f`** (`6` `normal → fuzzy`, `3` `dos → normal`, `1` `normal → gear`). Khi xét giao nghiêm ngặt trên cả `9` lượt chạy (3 kiến trúc × 3 seeds), số mẫu sai đồng thời giảm còn **`2` (`23f`)** và **`4` (`22f`)**, cho thấy đây là các khung biên khó chứ chưa đủ căn cứ kết luận không thể khắc phục.

### 2.2. Phân tích trọng tâm 2 — Bỏ sót tấn công `DoS FNR` trên `22f`
- Tấn công `DoS` trên bus CAN đặc trưng bởi việc bơm khung có `CAN ID = 0x000` (ưu tiên phân xử cao nhất).
- Khi `22f` loại bỏ trực tiếp cột `can_id_int`:
  - `mlp_22f` không có ngữ cảnh chuỗi nên bỏ sót trung bình **`41.33` khung DoS (`FNR = 6.82%`)**.
  - `cnn1d_22f` và `lstm_22f` nhờ học mẫu mật độ khung theo thời gian đã kéo `DoS FNR` giảm hơn **5×** xuống **`1.38%` (`8.33` khung)** và **`1.21%` (`7.33` khung)**.
  - Dù cải thiện rất lớn so với `MLP-22f`, mức `1.38%` vẫn cao gấp **`12.5×`** so với `cnn1d_23f` (`0.11%`). Do đó, trong thực tế triển khai nếu chọn `22f`, cần giám sát sát `DoS FNR` ở ngưỡng cảnh báo an toàn.

---

## 3. Bảng Đối chiếu 6 Lỗ hổng Tuần 5 (`W05-A4-W01..W06`)

Nguồn có cấu trúc: `results/w06_a4/w05_weakness_resolution_matrix.json`.

| Mã W05 | Mức độ W05 | Trạng thái sau W06 (`1D-CNN / LSTM`) | Bằng chứng định lượng (`observed`) |
|---|---|---|---|
| **W05-A4-W01** | `HIGH` | **Đã khắc phục rõ rệt (`RESOLVED_SUBSTANTIALLY`)** | `Benign FPR` giảm `1.54% → 0.43%` (`-71.8%`); FP `normal→fuzzy` giảm `101.0 → 31.7`; `Fuzzy Precision` tăng `65.8% → 85.3%`. |
| **W05-A4-W02** | `HIGH` | **Khắc phục một phần (`PARTIALLY_RESOLVED`)** | Nâng cấp kiến trúc `MLP → 1D-CNN` + `label_smoothing` giúp giảm lỗi tự tin cao `23f` (`98.67 → 58.33`, `-40.9%`) và `ECE-10` (`0.00449 → 0.00208`); riêng Temperature Scaling (`T=0.400`) giảm mạnh `ECE-10` nhưng làm tăng lỗi `≥0.90` trên cả 4 cấu hình W06 (`cnn1d_22f` lên `89.00`). |
| **W05-A4-W03** | `HIGH` | **Còn mở kèm đánh đổi DoS (`OPEN_WITH_NEW_DOS_TRADEOFF`)** | Loại trực tiếp `can_id_int` ở `22f` vẫn giữ chênh lệch `DoS FNR` gấp `12.5×` so với `cnn1d_23f` (`1.38%` vs `0.11%`). |
| **W05-A4-W04** | `MEDIUM` | **Giảm nhẹ theo thiết kế — chờ đo W07 (`PARTIALLY_MITIGATED`)** | Cửa sổ chuỗi & `log1p_clip` hướng tới giảm nhiễu đơn khung; cần chạy thực nghiệm perturbation đầu vào trực tiếp trên checkpoint W06 trước khi đóng băng Tuần 7. |
| **W05-A4-W05** | `MEDIUM` | **Đã bổ sung Guard 3D (`MITIGATED_BY_A4_3D_GUARD`)** | Kế thừa `src/w05_a4/guards.py` và mở rộng `validate_raw_can_sequence_batch` (kèm kiểm tra schema cột CAN) cho cửa sổ `(N, T, D)`; cần gắn tại cổng suy luận Demo W07. |
| **W05-A4-W06** | `LOW` | **Khắc phục trên `1D-CNN`, còn mở trên `LSTM-23f`** | `cnn1d_23f` đạt độ lệch chuẩn rất thấp (`±0.001234`), nhưng `lstm_23f` biến động mạnh (`±0.014028`). |

---

## 4. Nhận diện 3 Thiên lệch / Rủi ro Mới ở Tuần 6 (`W06-A4-B01..B03`)

1. **`W06-A4-B01` (`HIGH`) — Khoảng cách `DoS FNR` tồn dư giữa `22f` và `23f`:** `cnn1d_22f` (`1.38%`) và `lstm_22f` (`1.21%`) bỏ sót DoS cao hơn `11×–12.5×` so với `cnn1d_23f` (`0.11%`) tại các cửa sổ chuyển tiếp `normal/DoS`.
2. **`W06-A4-B02` (`MEDIUM`) — Biến động hạt giống lớn của `LSTM-23f`:** `lstm_23f` có `Macro-F1 std (ddof=1) = 0.014028` và `Benign FPR std = 0.003443` — lớn gấp **`11.4×`** và **`16.9×`** so với `cnn1d_23f` (`0.001234`), cho thấy độ nhạy cao hơn với khởi tạo ngẫu nhiên và động học huấn luyện qua các hạt giống `[42, 43, 44]`.
3. **`W06-A4-B03` (`MEDIUM`) — Giao lỗi biên chung trên các best seeds của 3 kiến trúc:** Có `17` mẫu (`23f`, chủ yếu `normal → gear`: `14/17 = 82.35%`) và `10` mẫu (`22f`, `6` `normal → fuzzy`, `3` `dos → normal`, `1` `normal → gear`) sai đồng thời ở best seeds của cả `MLP`, `1D-CNN` và `LSTM` (giảm còn `2/4` mẫu nếu tính giao cả `9` lượt chạy), cần ghi nhận rõ vào mục giới hạn hệ thống ở báo cáo `SGOD-P2-W07-A4`.

---

## 5. Bằng chứng Kiểm thử & Vệ sinh Kho mã

- **Bộ kiểm thử tự động (`tests/w06_a4/test_w06_a4_fp_fn_bias.py`):** **100% PASSED** khi chạy `pytest` từ thư mục gốc repo (xem `results/w06_a4/test_results.txt`).
- **Toàn vẹn & Vệ sinh:** Toàn bộ tệp cô lập trong `w06_a4/` (`scripts/w06_a4/`, `tests/w06_a4/`, `results/w06_a4/`, `reports/a4/week06/`), mã hóa **UTF-8 không BOM**, xuống dòng **LF**, **0 đường dẫn máy cá nhân**, **0 dữ liệu HCRL thô**, đối chiếu `results/w06_a4/SHA256SUMS.txt` khớp 100%.

