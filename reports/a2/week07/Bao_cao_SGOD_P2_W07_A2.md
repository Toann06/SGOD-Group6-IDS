# BÁO CÁO KỸ THUẬT ĐÓNG BĂNG ỨNG VIÊN MÔ HÌNH DEMO GĐ2, ADAPTER `sequence_3d` & KIỂM ĐỊNH ĐỘ BỀN ĐẦU VÀO (`SGOD-P2-W07-A2`)

| Thuộc tính | Thông tin chi tiết |
|---|---|
| **Dự án** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ** | `SGOD-P2-W07-A2` — Giai đoạn 2, Tuần 7 (`21/12/2026 – 27/12/2026`) |
| **Sinh viên phụ trách** | **A2 — Trương Trọng Tấn** (`@trongtan0079`) |
| **Trạng thái phát hành** | **`DEMO_RELEASE_CANDIDATE_PENDING_MENTOR`** *(không tự phê duyệt thay Mentor cho `D-02` / `DEC-007`)* |
| **Nhánh Git** | `feature/P2-W07-A2-demo-model-release` |
| **Cơ sở kế thừa & đối chiếu** | `W06-A2` (PR `#51`), `W06-A3` (PR `#49`), `W06-A4` (`v1.2`), `W06-A1` (PR `#55`), `W07-B1` (PR `#53` — `w07-1.0.0-rc1`, `K=5`, `seed 42`) |

---

## 1. Tóm tắt Điều hành

Nhiệm vụ **`SGOD-P2-W07-A2`** hoàn thiện gói ứng viên phát hành mô hình IDS cho Demo Giai đoạn 2 (`CANConv1DNet 23f` ứng viên chính, `CANConv1DNet 22f` ứng viên đối chứng, `MLPBaseline 23f` dự phòng) và đóng trực tiếp **4 hạng mục mở** được chuyển giao từ Tuần 6 (`W06-A1`, `W06-A2`, `W06-A4`):

1. **Adapter thống nhất `DemoSequenceModelAdapter` (`src/w07_a2/demo_release_adapter.py`):** Hỗ trợ nạp & xác minh đóng băng (`weights_only=True`, `require_frozen=True`, `verify_sha256=True`) cho cả mô hình chuỗi `sequence_3d` (`(B, 16, F)`) lẫn `frame_2d`, gắn sẵn **Guard 3D fail-closed** (`W05-A4-W05`), và vượt qua thực tế **`C3 serialize_weights/deserialize_weights` + `C2 fedavg`** với `SHA-256` bảo toàn `3/3` mô hình (`101,89 KiB` payload cho `cnn1d_23f`).
2. **Đóng điểm `G1` của `W06-A1` (`canonicalize_sample_id`):** Chuẩn hóa cặp `(source_file, int(source_line))` chặn hoàn toàn lỗ hổng định danh `"a:01"` vs `"a:1"` và không cắt chuỗi `<U64`. Xác minh trên lát cắt HCRL thật (`70.923` Train / `12.011` Val / `15.002` Test): **0 trùng lặp, 0 giao cắt**, độ dài ID lớn nhất là `25` ký tự (`<= 64`).
3. **Mở rộng lưới Calibration chỉ trên Validation (`T ∈ [0.15, 2.00]`, 186 điểm, không chạm Test):** Chính sách Demo định trước là **giữ nguyên checkpoint `W06-A2` đã đóng băng (`T = 0.40`)** để tránh thay đổi mã băm checkpoint và hạn chế nguy cơ over-sharpening khi tổng quát hóa. Quét lưới mở rộng trên Validation xác nhận nghiệm tối ưu Validation NLL là nội điểm thực sự (**`T = 0.35`** cho `cnn1d_23f`, **`T = 0.37`** cho `cnn1d_22f`, không còn chạm biên `0.40`). Báo cáo hậu kiểm trên Test xác nhận chính sách giữ `T = 0.40` đạt Test ECE-10 (`0.001879` vs `0.003563`), Brier (`0.008870` vs `0.008988`) và số lỗi tự tin cao (`55` vs `56`) không kém hơn nghiệm Val NLL; đồng thời adapter vẫn hỗ trợ tùy chọn `temperature = 1.0` nếu cần chế độ bảo thủ giảm lỗi `conf ≥ 0.90` xuống `31` mẫu.
4. **Đóng thực nghiệm `W05-A4-W04` (Stress Test nhiễu đầu vào trên `15.002` mẫu Test thật):** Trong phạm vi các kịch bản đã đo (`seed 42`, nhiễu `5% = 750` khung ngẫu nhiên), `CANConv1DNet` ghi nhận **`0,00%` flip rate** dưới nhiễu payload `±1` và `±5` byte, và **`0,147%`** (`23f`) / **`0,100%`** (`22f`) flip rate dưới đột biến **`IAT 10×`** (kết quả quan sát trên pipeline W06 hiện tại, chưa thực hiện ablation tách riêng `log1p_clip`).

---

## 2. Danh mục Ứng viên Mô hình Demo GĐ2, Độ trễ CPU & Kích thước FL

Đo trực tiếp trên CPU (`Python 3.13.5`, `PyTorch 2.15.0+cpu`, `batch_size = 256`, 10 lượt sau 2 lượt warm-up) và chạy round-trip qua `src/federated/serialization.py` (`C3`) + `src/fl/aggregation.py` (`C2 fedavg`):

| Ứng viên | Vai trò Demo | Model ID / Ver | Tham số | Raw `float32` | C3 Wire Payload | Độ trễ CPU (`batch 256`) | Độ trễ / khung | `C3 + C2 FedAvg` |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`cnn1d_23f`** | **Chính (đề xuất)** | `cnn1d_seq` / `2.0.0` | **25.797** | 100,77 KiB | **101,89 KiB** (`104.340 B`) | `2,2038 ± 0,2213 ms` | **`0,0086 ms`** | **PASS (`SHA` khớp)** |
| `cnn1d_22f` | Đối chứng `22f` | `cnn1d_seq` / `2.0.0` | 25.605 | 100,02 KiB | 101,14 KiB (`103.572 B`) | `1,9229 ± 0,0882 ms` | `0,0075 ms` | **PASS (`SHA` khớp)** |
| `mlp_23f` | Dự phòng (`frame_2d`) | `mlp_baseline` / `1.0.0` | 12.037 | 47,02 KiB | 47,85 KiB (`49.003 B`) | `0,2910 ± 0,0105 ms` | `0,0011 ms` | **PASS (`SHA` khớp)** |

- **Khả năng đáp ứng thời gian thực CAN bus:** Với độ trễ **`0,0086 ms/khung`** (~`116.000` khung/giây theo batch trên CPU), `cnn1d_23f` dư tải gấp nhiều lần lưu lượng mạng CAN thực tế (~`2.000–8.000` khung/giây ở 1 Mbps), trong khi gói trọng số FL chỉ ~`102 KiB`/vòng/client.
- **Liên kết với `W07-B1` (PR `#53` — `w07-1.0.0-rc1`):** Phù hợp trực tiếp cho cấu hình FL `K = 5` client (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `label_K5_a0.5_seed42`). Việc chạy chính thức 3 vòng FL đa client thuộc phạm vi `B3`/`C2` (W07-A2 không tự tuyên bố đã chạy xong FL 3-round).

---

## 3. Kết quả Quét lưới Calibration chỉ trên Validation (`T ∈ [0.15, 2.00]`)

Nguồn: `results/w07_a2/w07_a2_calibration_sweep.csv` (mọi bước tìm `T` chỉ dùng `Val 12.011` mẫu; `Test 15.002` mẫu chỉ dùng báo cáo đối chứng):

| Mô hình | Chính sách | `T` | Val ECE-10 | Val Lỗi `≥0.90` | Test Macro-F1 | Test ECE-10 (↓) | Test Brier (↓) | Test Lỗi `≥0.90` (↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn1d_23f` | Không hiệu chuẩn | `1.00` | `0.145224` | `4` | `0.979384` | `0.150188` | `0.041257` | **`31`** |
| **`cnn1d_23f`** | **W06 đóng băng (khuyến nghị)** | **`0.40`** | `0.001699` | `12` | `0.979384` | **`0.001879`** | **`0.008870`** | `55` |
| `cnn1d_23f` | Tối ưu Val NLL & ECE | `0.35` | **`0.000345`** | `12` | `0.979384` | `0.003563` | `0.008988` | `56` |
| `cnn1d_22f` | Không hiệu chuẩn | `1.00` | `0.144568` | `5` | `0.973645` | `0.147848` | `0.046938` | **`36`** |
| **`cnn1d_22f`** | **W06 đóng băng** | **`0.40`** | `0.001182` | `21` | `0.973645` | **`0.004932`** | **`0.015809`** | `100` |
| `cnn1d_22f` | Tối ưu Val NLL | `0.37` | `0.000632` | `21` | `0.973645` | `0.006223` | `0.015926` | `102` |
| `cnn1d_22f` | Tối ưu Val ECE | `0.38` | **`0.000321`** | `21` | `0.973645` | `0.005878` | `0.015886` | `100` |

**Kết luận Calibration:** Chính sách Demo định trước là **giữ nguyên checkpoint `W06-A2` đã đóng băng (`T = 0.40`)** nhằm tránh thay đổi artifact đã nghiệm thu và hạn chế rủi ro quá sắc xác suất (over-sharpening). Quét lưới chỉ trên Validation xác nhận nghiệm tối ưu NLL nằm nội điểm tại `T = 0.35` (`23f`) và `T = 0.37` (`22f`); kết quả đánh giá hậu kiểm trên Test được báo cáo hoàn toàn độc lập cho thấy việc giữ `T = 0.40` là hợp lý và không cần đóng băng lại checkpoint.

---

## 4. Kết quả Stress Test Nhiễu Đầu vào Thực nghiệm (`W05-A4-W04`)

Nguồn: `results/w07_a2/w07_a2_input_perturbation_stress.csv` (`5%` = `750` khung Test ngẫu nhiên, seed `42`, tính lại đầy đủ đặc trưng thời gian nhân quả trước khi suy luận):

| Mô hình | Kịch bản nhiễu (`750` khung) | Accuracy | Macro-F1 | Benign FPR | DoS FNR | Fuzzy FNR | Flip Rate (↓) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cnn1d_23f` | `clean_baseline` | `0.994867` | `0.979384` | `0.004374` | `0.000000` | `0.000000` | `0.000000` |
| `cnn1d_23f` | `iat_burst_5x_5pct` | `0.994667` | `0.979050` | `0.004374` | `0.000000` | `0.000000` | `0.000333` |
| `cnn1d_23f` | `iat_burst_10x_5pct` | `0.994334` | `0.979490` | `0.003888` | `0.006601` | `0.005208` | **`0.001466`** |
| `cnn1d_23f` | `payload_jitter_pm1_5pct` | `0.994867` | `0.979384` | `0.004374` | `0.000000` | `0.000000` | **`0.000000`** |
| `cnn1d_23f` | `payload_jitter_pm5_5pct` | `0.994867` | `0.979384` | `0.004374` | `0.000000` | `0.000000` | **`0.000000`** |
| `cnn1d_23f` | `can_id_spoof_11bit_5pct` | `0.976336` | `0.892812` | `0.017737` | `0.026403` | `0.000000` | `0.019397` |
| `cnn1d_22f` | `clean_baseline` | `0.991201` | `0.973645` | `0.004455` | `0.014851` | `0.000000` | `0.000000` |
| `cnn1d_22f` | `iat_burst_5x_5pct` | `0.990935` | `0.972152` | `0.004697` | `0.014851` | `0.000000` | `0.000267` |
| `cnn1d_22f` | `iat_burst_10x_5pct` | `0.990601` | `0.970103` | `0.004697` | `0.018152` | `0.000000` | **`0.001000`** |
| `cnn1d_22f` | `payload_jitter_pm1_5pct` | `0.991201` | `0.973645` | `0.004455` | `0.014851` | `0.000000` | **`0.000000`** |
| `cnn1d_22f` | `payload_jitter_pm5_5pct` | `0.991201` | `0.973645` | `0.004455` | `0.014851` | `0.000000` | **`0.000000`** |
| `cnn1d_22f` | `can_id_spoof_11bit_5pct` | `0.976470` | `0.899572` | `0.012878` | `0.026403` | `0.000000` | `0.015065` |

- **Đánh giá:** Trong phạm vi kịch bản đã đo (`seed 42`, nhiễu `5% = 750` khung ngẫu nhiên, chưa thực hiện ablation tách riêng `log1p_clip`), cả `cnn1d_23f` và `cnn1d_22f` đều ghi nhận `0,00%` đảo nhãn trước nhiễu byte payload `±1`/`±5` và tỷ lệ đảo nhãn rất thấp (`≤ 0,15%`) trước đột biến `IAT 10×`. Dưới kịch bản giả mạo `CAN ID` ngẫu nhiên 11-bit (có tính lại đặc trưng thời gian theo nhóm ID), `22f` có tỷ lệ đảo nhãn thấp hơn nhẹ (`1,51%` vs `1,94%`).

---

## 5. Minh chứng Kiểm thử, Toàn vẹn & Hạn chế

- **Kiểm thử & Kiểm tra tĩnh:** `pytest tests/w07_a2/test_w07_a2_demo_release.py` (**5/5 PASSED**), `ruff check --target-version py310` (**0 lỗi**), `pyrefly check` (**0 lỗi**), `AST Python 3.10` (**6/6 tệp**), `results/w07_a2/SHA256SUMS.txt` khớp `100%`, `0` CRLF / `0` BOM / `0` đường dẫn cá nhân.
- **Hạn chế minh bạch:** Báo cáo này đánh giá trên lát cắt HCRL 100k chuẩn hóa và kiểm chứng `C3/C2 FedAvg` ở mức unit/adapter; kết quả chạy 3 vòng FL đa client `K=5` (`IID`/`Non-IID`) trên partition `W07-B1` thuộc trách nhiệm tích hợp tiếp theo của `B3`/`C2` và tổng hợp bởi `W07-A3`.
