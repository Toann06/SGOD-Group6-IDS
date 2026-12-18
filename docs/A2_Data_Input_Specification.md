# A2 – DATA INPUT SPECIFICATION (ĐẶC TẢ DỮ LIỆU ĐẦU VÀO IDS)

- **Phiên bản Schema**: `0.1.0-mock` (`MOCK` / `PROPOSED – CHƯA CHỐT`)
- **Nhiệm vụ**: A2 – Đặc tả input tensor/feature order cho IDS, bài toán Binary/Multiclass đề xuất
- **REQ liên quan**: `REQ-01` (`CONFIRMED` mã REQ từ giao nhiệm vụ; nội dung chi tiết REQ-01 chưa có trong workspace -> `OPEN`)
- **Owner / Reviewer**: Owner `A2` (chưa gán người) | Reviewer đề xuất `A3`
- **Tình trạng dữ liệu từ Nhóm B**: `BLOCKED` (chưa có dataset thật, chưa có schema chính thức, chưa có hợp đồng A/B/C trong workspace)

---

## 1. Bối cảnh và Căn cứ Nghiên cứu

### 1.1. Tóm tắt kiểm tra đầu vào trong workspace
Qua kiểm tra toàn bộ workspace `SGOD_RESEARCH_LIBRARY_V1.0`:
- Đã có: Bộ thư viện nghiên cứu `SGOD_RESEARCH_LIBRARY/` gồm 05 bài báo (`R01`–`R05`) và 04 tài liệu tổng hợp (`SGOD_Literature_Review_and_Technical_Synthesis_V1.0.docx`, `SGOD_Research_Gaps_and_Team_Questions_V1.0.docx`, `SGOD_Literature_Comparison_and_Decision_Matrix_V1.0.xlsx`, `SGOD_Technical_Decision_Log_Template_V1.0.docx`).
- Chưa có: Kết quả tuần 1, Architecture v1, dataset thật từ nhóm B, danh sách feature chính thức, label chính thức, hợp đồng giao tiếp A/B/C, mã nguồn preprocessing/IDS có sẵn.
- Hệ quả: Đặc tả dưới đây sử dụng **schema tham chiếu CAN Bus ở trạng thái `MOCK` / `PROPOSED`** để phục vụ phát triển và kiểm thử pipeline, sẵn sàng thay thế bằng schema chính thức khi nhóm B bàn giao mà không phải viết lại pipeline.

### 1.2. Căn cứ từ Thư viện Nghiên cứu SGOD
| Nguồn | Trích dẫn trong PDF | Nội dung áp dụng cho A2.1 | Trạng thái cho SGOD |
|---|---|---|---|
| **R01** (Bounceur et al., *Sci. Rep.* 2026, DOI: `10.1038/s41598-026-64490-z`) | Section 2.1 (tr. 6–8, Fig. 1): Cấu trúc chuẩn CAN Data Frame gồm Arbitration ID (11-bit chuẩn / 29-bit mở rộng), DLC (4-bit, 0–8 bytes), Data Payload (tối đa 8 bytes / 64 bits). Section 3.1–3.2 (tr. 18–20, Table 2): Dùng CICIoV2024; loại bỏ `time of day`, `CAN arbiter string formats`, tên file, timestamp; giữ lại `ID` và `DATA_0`..`DATA_7`. | Làm cơ sở định nghĩa các trường ứng viên cho domain CAN Bus (`can_id`, `dlc`, `data_0..data_7`) và danh sách cột metadata/leakage cần loại bỏ (`timestamp`, string format, file name). | `PROPOSED` (không sao chép nguyên CICIoV2024 làm dataset chính thức của SGOD nếu nhóm chưa duyệt). |
| **R02** (Nguyen et al., *IEEE TMLCN* 2025, DOI: `10.1109/TMLCN.2025.3585842`) | Section III (tr. 4, Table 2): Trích xuất 115 đặc trưng thống kê trên 5 cửa sổ thời gian (100ms, 500ms, 1.5s, 10s, 1min) cho mạng IoT (N-BaIoT). | Tham khảo nguyên tắc nếu SGOD mở rộng sang đặc trưng thống kê theo cửa sổ thời gian; không áp dụng trực tiếp 115 features IoT cho CAN Bus. | Tham khảo bổ sung (`OPEN`). |
| **R03** (Kausar et al., *IEEE OAJPE* 2025, DOI: `10.1109/OAJPE.2025.3631069`) | Section VI-A (tr. 7): Chuẩn hóa zero-mean unit-variance trên chuỗi cảm biến CPPS ($T=10$ timesteps). | Ghi nhận yêu cầu đồng nhất schema và chuẩn hóa giữa các FL client để đảm bảo vector cập nhật/hash khớp nhau. | Tham khảo kỹ thuật (`PROPOSED`). |
| **R04** (Oyedemi et al., *Cureus J. Comput. Sci.* 2026, DOI: `10.7759/s44389-026-00128-5`) | Materials & Methods – Data cleaning (tr. 7–8, Eq. 1–7): Loại bỏ giá trị thiếu/NaN, loại bỏ bản ghi trùng, **loại bỏ định danh gây leakage** (`source IP`, `destination IP`, `timestamp`, `flow ID`). | Áp dụng nguyên tắc loại bỏ định danh/context leakage (`timestamp`, `record_id`, `source_node`) trước khi tạo input tensor cho IDS. | `PROPOSED` cho quy tắc chống leakage. |
| **R05** (Bessaad et al., *IEEE AMCAI* 2023, DOI: `10.1109/AMCAI59331.2023.10431515`) | Section V–VI (tr. 5–6): Cooperative IDS chia sẻ alert trên CICIDS2017 (80 flow features). | Phân biệt: R05 là Cooperative IDS chia sẻ cảnh báo, không phải CAN Bus FL-IDS. | Không dùng schema CICIDS2017 cho A2. |

> **[AI ANALYSIS] Lưu ý quan trọng về R01**: Trong R01 Algorithm 1 (tr. 27–28, Lines 1–3), bài báo mô tả bước chuẩn hóa và upsampling toàn bộ `D` trước khi phân chia cho client và tách train/test 80:20. Nếu áp dụng y nguyên sẽ gây **data leakage** (thống kê mean/std và mẫu nhân bản lọt từ test vào train). Do đó, thiết kế SGOD A2 **bắt buộc sửa lỗi phương pháp này**: tách tập `train / val / test` **trước**, sau đó mới `fit` scaler/imputer trên `train`.

---

## 2. Nguồn Dữ liệu và Phạm vi Hiện tại

- **Tên nguồn dữ liệu chính thức**: `OPEN` / `BLOCKED` (chờ nhóm B xác nhận dataset CAN Bus chính thức, ví dụ: dữ liệu thu thập nội bộ, CICIoV2024, Car-Hacking, hoặc nguồn do nhóm/Mentor chốt).
- **Nguồn dữ liệu phục vụ phát triển hiện tại (`MOCK`)**: Bộ sinh dữ liệu giả lập CAN-Bus dạng bảng (`src/a2_input_spec/mock_data.py`), schema `0.1.0-mock`, dùng để kiểm thử end-to-end validation, preprocessing, tensor conversion và EDA demonstration.
- **Cảnh báo**: Mọi số liệu sinh từ `mock_data.py` chỉ là dữ liệu minh họa (`MOCK`), **không phải dữ liệu thực nghiệm của SGOD**.

---

## 3. Data Dictionary (`0.1.0-mock` – `PROPOSED / MOCK`)

### 3.1. Nhóm trường Feature đầu vào mô hình (`FEATURE_ORDER`)

| STT | Tên Feature | Mô tả / Ý nghĩa | Kiểu dữ liệu (Raw -> Tensor) | Đơn vị | Giá trị hợp lệ | Bắt buộc / Tùy chọn | Dùng Training | Dùng Inference | Nguy cơ Leakage | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `can_id` | Định danh phân xử CAN (Arbitration ID) dưới dạng số nguyên thập phân (`int`). Quy định độ ưu tiên gói tin trên bus (R01 tr. 7, 20). | `int64` -> `float32` (sau scaling) | ID số nguyên | `0 <= can_id <= 536870911` (11-bit chuẩn: `0..2047`; 29-bit mở rộng: `0..2^29-1`) | Bắt buộc (`MOCK`) | Có | Có | Trung bình: nếu attack giả mạo chỉ dùng một số ID cố định chưa thấy ở ngoài tập test, mô hình có thể học vẹt ID (cần kiểm chứng trên dữ liệu thật của nhóm B). | `PROPOSED` / `MOCK` |
| 2 | `dlc` | Data Length Code – số byte dữ liệu hợp lệ trong payload (R01 tr. 7, Fig. 1 tr. 8). | `int64` -> `float32` | bytes | `0 <= dlc <= 8` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 3 | `data_0` | Byte dữ liệu thứ 0 của payload CAN (R01 tr. 20). | `int64` -> `float32` | byte (`0..255`) | `0 <= data_0 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 4 | `data_1` | Byte dữ liệu thứ 1 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_1 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 5 | `data_2` | Byte dữ liệu thứ 2 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_2 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 6 | `data_3` | Byte dữ liệu thứ 3 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_3 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 7 | `data_4` | Byte dữ liệu thứ 4 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_4 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 8 | `data_5` | Byte dữ liệu thứ 5 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_5 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 9 | `data_6` | Byte dữ liệu thứ 6 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_6 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |
| 10 | `data_7` | Byte dữ liệu thứ 7 của payload CAN. | `int64` -> `float32` | byte (`0..255`) | `0 <= data_7 <= 255` | Bắt buộc (`MOCK`) | Có | Có | Thấp | `PROPOSED` / `MOCK` |

> **Lưu ý về feature thời gian (`delta_t`)**: Trong `0.1.0-mock`, `delta_t` (khoảng thời gian giữa 2 khung CAN liên tiếp cùng `can_id` hoặc toàn bus) **chưa được đưa vào `FEATURE_ORDER` mặc định** vì chưa xác nhận được dataset của nhóm B có cung cấp timestamp đáng tin cậy hay là dữ liệu tổng hợp không theo thứ tự thời gian (R01 tr. 48 cũng nêu sự khác biệt giữa log thô dạng stream và dataset dạng trường cố định). Nếu nhóm B bàn giao log CAN có timestamp tuần tự, nên xem xét thêm `delta_t` ở phiên bản schema tiếp theo (`PROPOSED / OPEN`).

### 3.2. Nhóm trường Metadata / Định danh loại trừ (Leakage Exclusion)

| Tên cột | Mô tả | Lý do loại trừ khỏi Feature Input | Dùng Training (làm feature) | Dùng Inference (làm feature) | Căn cứ |
|---|---|---|---|---|---|
| `timestamp` | Thời điểm ghi nhận gói tin | Gây shortcut learning / memorization theo khung giờ thu thập; làm hỏng tổng quát hóa. | **Không** (chỉ có thể dùng để sort trước khi tách hoặc tính `delta_t` nếu cần). | **Không** | R01 tr. 19–20; R04 Eq. 5–7 tr. 7 |
| `record_id` | Mã định danh dòng / flow ID | Định danh tuần tự gắn với thứ tự file hoặc phiên ghi tấn công -> leakage trực tiếp. | **Không** | **Không** | R04 Eq. 7 tr. 7 |
| `source_node` | Định danh ECU / client / file nguồn | Rò rỉ nguồn thu thập / nhãn ngầm từ tên file kịch bản tấn công. | **Không** | **Không** | R01 tr. 20; R04 Eq. 7 tr. 7 |

### 3.3. Trường Nhãn mục tiêu (`Label / Target`)

| Tên cột | Kiểu dữ liệu | Giá trị hợp lệ (`MOCK` / `PROPOSED`) | Dùng Training | Dùng Inference | Ghi chú |
|---|---|---|---|---|---|
| `label` | `string` (raw) -> `int64` (tensor target) | Xem bảng mapping tại [A2_Binary_vs_Multiclass.md](A2_Binary_vs_Multiclass.md). Ví dụ mock: `Benign`, `DoS`, `Spoofing-GAS`, `Spoofing-RPM`, `Spoofing-SPEED`, `Spoofing-STEERING_WHEEL`. | **Có** (chỉ làm target `y`, **cấm tuyệt đối** lọt vào `X`) | **Không** (bị kiểm tra chặn nếu xuất hiện trong feature tensor) | `PROPOSED – CHƯA CHỐT` |

---

## 4. Quy tắc Xử lý Dữ liệu Bất thường, Thiếu và Trùng lặp

1. **Dataset rỗng (`len(df) == 0`)**: Từ chối ngay lập tức bằng `SchemaValidationError`.
2. **Missing values (`NaN`, `None`, `±inf`)**:
   - Mặc định đề xuất (`missing_strategy="drop"`, tham chiếu R04 Eq. 1–2 tr. 7): loại bỏ toàn bộ bản ghi có missing value trong cột feature hoặc label để tránh suy diễn sai mẫu byte CAN (CAN payload bytes là giá trị rời rạc theo tín hiệu ECU, nội suy trung bình có thể tạo khung tin không hợp lệ).
   - Tùy chọn dự phòng (`missing_strategy="median"`): chỉ fit giá trị median trên tập `train`, sau đó `transform` cho `val/test/inference` để tránh leakage.
   - Ở chế độ `inference` nghiêm ngặt: từ chối sample có `NaN/Inf` thay vì tự điền ngầm.
3. **Invalid values / Sai kiểu dữ liệu**:
   - Feature số chứa chuỗi không parse được sang số -> `SchemaValidationError`.
   - Giá trị ngoài miền hợp lệ (`dlc < 0` hoặc `dlc > 8`; `data_i < 0` hoặc `data_i > 255`; `can_id < 0` hoặc vượt 29-bit) -> `SchemaValidationError`.
   - Lưu ý bổ sung: trường hợp `dlc < 8` ở CAN thực tế, các byte dư `data_{dlc}..data_7` thường được padding `0` hoặc giá trị mặc định. Quy tắc padding thực tế cần nhóm B xác nhận (`OPEN`).
4. **Duplicate handling (`duplicate_strategy`)**:
   - **[AI ANALYSIS – Khác biệt domain CAN Bus vs IoT Flow]**: Trong R04 (Eq. 3–4 tr. 7), tác giả loại bỏ toàn bộ bản ghi flow trùng lặp trên Bot-IoT. Tuy nhiên trên mạng **CAN Bus**, các ECU gửi định kỳ cùng một thông điệp trạng thái (ví dụ giữ ga/tốc độ ổn định) tạo ra các khung tin giống hệt nhau về `can_id, dlc, data_0..7` một cách **hoàn toàn bình thường**, và tấn công DoS/Replay cũng có thể lặp khung tin. Nếu loại bỏ bản ghi trùng lặp một cách mù quáng khi chưa có `timestamp`/`delta_t`, phân phối tần suất tấn công DoS có thể bị méo.
   - **Đề xuất cho SGOD (`PROPOSED`)**: Giữ mặc định `duplicate_strategy="keep"` cho dữ liệu khung CAN thô, đồng thời ghi nhận số lượng bản ghi trùng trong báo cáo EDA; chỉ bật `duplicate_strategy="drop"` nếu nhóm B xác nhận bản ghi trùng là lỗi log/artifact thu thập (`OPEN`).

---

## 5. Ranh giới Bàn giao với Các Thành viên Khác

- **Nhận từ Nhóm B (Chưa bàn giao – `BLOCKED`)**: Dataset CAN Bus thật, danh sách cột, đơn vị, quy ước padding khi `dlc < 8`, và bộ nhãn chuẩn.
- **Bàn giao cho Nhóm Model / FL (A1 / C / ML Team)**:
  - `FeatureSpec` phiên bản hóa (`src/a2_input_spec/feature_config.py`)
  - `IDSPreprocessingPipeline` + artifact `.joblib` & `.json` (`src/a2_input_spec/preprocessing.py`)
  - Tensor validator (`src/a2_input_spec/tensor_validation.py`)
- **Lưu ý tích hợp Federated Learning (tham chiếu R02, R03, R04)**:
  - Trong FL, mọi client tham gia FedAvg **bắt buộc** dùng cùng `schema_version` và `FEATURE_ORDER` để kích thước lớp đầu vào (`n_features`) và lớp đầu ra (`n_classes`) khớp nhau khi tính trung bình trọng số và kiểm chứng SHA-256 hash trên Blockchain.
