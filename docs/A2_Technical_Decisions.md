# A2 – TECHNICAL DECISIONS & DECISION LOG (NHẬT KÝ QUYẾT ĐỊNH KỸ THUẬT)

Tài liệu này tuân thủ cấu trúc và quy tắc của `SGOD_Technical_Decision_Log_Template_V1.0.docx` trong thư viện nghiên cứu SGOD.
Mọi hạng mục chưa có xác nhận từ A1 / Nhóm trưởng / Mentor / Nhóm B đều được giữ ở trạng thái `PROPOSED`, `OPEN`, `MOCK` hoặc `BLOCKED`. **Không tự chuyển `PROPOSED` thành `CONFIRMED`.**

---

## 1. Quy ước Trạng thái

- `CONFIRMED`: Đã có căn cứ xác nhận chính thức từ đề tài/Requirements/người có thẩm quyền.
- `PROPOSED`: Đề xuất kỹ thuật của A2 dựa trên nghiên cứu R01–R05 và nguyên tắc ML engineering.
- `OPEN`: Chưa đủ thông tin từ nhóm/Mentor/Nhóm B để chốt.
- `MOCK`: Dùng dữ liệu hoặc schema giả lập phục vụ phát triển khi chưa có dữ liệu thật.
- `BLOCKED`: Bị chặn xác nhận chính thức do thiếu đầu vào bắt buộc từ nhóm khác.

---

## 2. Bảng Tổng hợp Quyết định Liên quan A2

| ID | Chủ đề | Trạng thái | Phân loại nguồn | Căn cứ nghiên cứu (R01–R05) | Tóm tắt nội dung & lý do | Hạn chế / Điều cần xác nhận |
|---|---|---|---|---|---|---|
| **A2-D01** | Domain ưu tiên của dữ liệu IDS là **CAN Bus trong xe / mạng điều khiển phân tán** | `CONFIRMED` (định hướng đề tài) / `OPEN` (dataset cụ thể) | Đề tài SGOD + `README_SGOD_RESEARCH_LIBRARY.txt` | R01 (CAN Bus FL-IDS, tr. 3, 6–10) | Tập trung vào dữ liệu CAN Bus thay vì IoT flow (R04) hay Power grid (R03) hay CICIDS2017 (R05). | Chờ Nhóm B xác nhận dataset CAN Bus chính thức (tương ứng `D-06` trong Decision Log tổng). |
| **A2-D02** | Đầu vào Nhóm B (`B1/B2 Repository`, `Schema`, `Fixture 12 dòng` vs `Full Raw HCRL 17.55M`) & `REQ-01 V1.3` | `PARTIAL` (Repo & schema B1/B2: Đã nhận; Fixture `12` dòng & Synthetic B2: Đã test; **`A1-W1-03 REQ-01 V1.3`**: đã ghi nhận theo hồ sơ A1 W1 nhưng ngưỡng định lượng còn `OPEN`; **Full Raw `17.55M` & License `D1`: `BLOCKED`**) | Đối chiếu B1/B2 & A1 W1 | B1 (`data_specification_v0.2.md`), B2 (`source_review_v1.md`) | Không gộp toàn bộ Nhóm B hay `REQ-01` thành "chưa có": đã tách rõ những phần đã nhận/đối chiếu/kiểm thử khỏi `Full HCRL 17.55M` và `HCRL License` đang `BLOCKED`. | Chờ Mentor chốt D1 (license) & D2 (dataset chính thức), đường dẫn 5 file raw, và A1/Mentor chốt ngưỡng định lượng `REQ-01` (kèm đồng bộ tệp `A1-W1-03` vào thư mục thư viện). |
| **A2-D03** | Schema A2 `1.0.0`, Payload Encoding Contract & Missing Byte trong DLC (`v1.2`) | `PROPOSED` / `PENDING_APPROVAL` | Tích hợp A2 + B1/B2 | B1 `preprocess.py` (18 cột); B2 `feature_extraction.py` | Adapter `src/a2_input_spec/adapter.py` bổ sung `payload_encoding="hex"\|"decimal"\|"auto"` + `strict_encoding`; mặc định từ chối byte thiếu trong DLC (`within_dlc_missing_policy="reject"` hoặc `"mark_missing"` giữ `NaN + mask=0`), không tự điền `0x00`; hỗ trợ CAN ID 11/29-bit. | Chờ A3/B2/C1/C2 xác nhận hợp đồng encoding và Mentor chốt `DEC-007` (`hcrl_frame_18` vs Baseline-A/B) + `DEC-009`. |
| **A2-D04** | Loại bỏ cột định danh/thời gian gây Data Leakage (`timestamp`, `record_id`, `source_node`) khỏi input tensor | `PROPOSED` | Đề xuất A2 | R01 Section 3.2 (tr. 19–20); R04 Eq. 5–7 (tr. 7) | Ngăn mô hình học thuộc ngữ cảnh thu thập / tên file / flow ID thay vì hành vi tấn công. | Cần Nhóm B kiểm tra danh sách cột thật xem còn cột nào chứa metadata/leakage không. |
| **A2-D05** | Sửa quy trình tiền xử lý để **không fit scaler và không upsample trước khi split** | `PROPOSED` | Phân tích AI + R04 | R01 Alg. 1 (tr. 27–28) có nguy cơ leakage; A2 khắc phục bằng split-first | R01 chuẩn hóa và upsample `D` trước khi tách train/test 80:20. A2 tách stratified train/val/test trước, chỉ fit scaler trên `X_train`. | Đề xuất áp dụng bắt buộc cho SGOD; chờ A3 review và Nhóm FL/C thống nhất. |
| **A2-D06** | Input Tensor dạng nền tảng 2D `(batch_size, n_features)` với `dtype=float32` | `PROPOSED` | Đề xuất A2 | R01 Fig. 5 (tr. 23); R04 (tr. 18); R03 (tr. 7) | Không tự mặc định sequence 3D `(batch, seq_len, n_features)` khi chưa chốt model và chưa có dữ liệu chuỗi liên tục; hỗ trợ optional sequence validation khi cần. | Chờ Nhóm Model / A1 chốt kiến trúc IDS (`MLP/CNN-1D/LSTM/Tree`). |
| **A2-D07** | Bài toán phân loại: **Multiclass ưu tiên nếu đủ nhãn/mẫu; Binary làm baseline / phương án dự phòng** | `OPEN` / `PROPOSED` | Phân tích AI + R01/R03/R04 | R01 (6-class CAN); R04 (5-class + per-class FPR); R03 (Binary) | Hỗ trợ cả hai chế độ trong `LabelMapper`; khuyến nghị Multiclass nếu dữ liệu thật có nhãn tấn công rõ ràng, vẫn giữ Binary để đối chiếu và giảm nhạy cảm non-IID. | **Chờ Mentor / Nhóm trưởng / A1 chốt chính thức Binary hay Multiclass.** |
| **A2-D08** | Xử lý bản ghi trùng lặp (`duplicate_strategy="keep"` mặc định cho khung CAN) | `PROPOSED` / `OPEN` | Phân tích AI đối chiếu R04 | R04 Eq. 3–4 (tr. 7) drop duplicate; đặc thù CAN Bus R01 tr. 6, 9 | Trên CAN Bus, khung tin hợp lệ gửi định kỳ và DoS flood đều có payload giống hệt nhau; drop trùng lặp không có timestamp có thể làm sai tần suất. | Chờ Nhóm B xác nhận dữ liệu thật có trùng lặp do lỗi ghi log hay do chu kỳ bus tự nhiên. |
| **A2-D09** | Chiến lược Normalization & CAN ID Scaling cho 11-bit/29-bit (`v1.2`) | `PROPOSED` / `OPEN` | R01/R03 vs R02/R04 | R01 tr. 20 & R03 tr. 7 (`StandardScaler`); R02 tr. 10 & R04 tr. 9 (`MinMaxScaler`) | Loại bỏ mẫu số `/2047` dùng chung cho 29-bit; cung cấp `encode_can_id_fixed_domain()` (`type_separated` tách 11-bit `/2047` & 29-bit `/536870911` kèm `is_extended`, `domain_29bit`) và `encode_can_id_bit_vector()` (`PROPOSED`), bên cạnh `StandardScaler` fit train-only hoặc Federated stats. | Chờ thống nhất với A1 / A3 / Nhóm FL về mã hóa CAN ID và cơ chế chuẩn hóa dữ liệu phân tán. |
| **A2-D10** | Kiến trúc tích hợp FL-Blockchain (tham khảo R02–R04) giữ ngoài phạm vi code A2, chỉ chuẩn hóa schema/artifact version interface | `PROPOSED` | Phạm vi nhiệm vụ A2 | R02 (model discrepancy), R03/R04 (SHA-256 hash verification) | A2 không tự code smart contract hay vòng FedAvg; thay vào đó xuất `schema_version`, `feature_order`, `num_classes` nhất quán để đảm bảo kích thước tensor trọng số đồng bộ giữa các FL client. | Chờ hợp đồng giao tiếp A/B/C từ A1. |

---

## 3. Chi tiết Phân tích một số Quyết định Trọng tâm (Theo mẫu Template SGOD)

### Quyết định A2-D05: Thứ tự Split và Fit Preprocessing (Chống Data Leakage)
- **Vấn đề cần quyết định**: Nên `fit` scaler/balancer trước khi tách tập train/test (như mô tả Algorithm 1 của R01) hay sau khi tách?
- **Các phương án đã xem xét**:
  1. Fit scaler & upsampling trên toàn bộ dataset rồi mới split (theo R01 tr. 27–28).
  2. Tách `train / val / test` (stratified) trước, chỉ fit imputer/scaler (và resampling nếu dùng) trên `train`, sau đó `transform` trên `val/test`.
- **Căn cứ từ bài báo**: R01 Algorithm 1 tr. 27–28 (Lines 1–3); R04 tr. 7 (nhấn mạnh chống leakage).
- **Phương án được chọn (`PROPOSED`)**: Phương án 2.
- **Lý do chọn**: Tránh lọt thông tin phân phối (`mean`, `std`, `min`, `max`) hoặc bản sao mẫu từ tập test vào quá trình huấn luyện, đảm bảo đánh giá trung thực khi nghiệm thu SGOD.

### Quyết định A2-D07: Lựa chọn Binary vs Multiclass Classification
- **Vấn đề cần quyết định**: SGOD sử dụng Binary (`Normal=0, Attack=1`) hay Multiclass (`Normal` + từng loại tấn công)?
- **Các phương án đã xem xét**:
  1. Chỉ Binary.
  2. Chỉ Multiclass.
  3. Kiến trúc pipeline hỗ trợ cả 2 chế độ; đề xuất Multiclass làm mục tiêu chính (nếu dữ liệu thật cho phép) và Binary làm baseline.
- **Căn cứ từ bài báo**: R01 (Multiclass 6 lớp CAN Bus, tr. 19); R04 (Multiclass 5 lớp IoT + per-class FPR, tr. 8, 17–19); R03 (Binary FDIA, tr. 7).
- **Phương án đề xuất (`PROPOSED – CHƯA CHỐT`)**: Phương án 3. Cần Nhóm trưởng / Mentor chốt phương án chính thức sau khi có dữ liệu từ Nhóm B.

---

## 4. Câu hỏi Cần A1 / Nhóm trưởng / Mentor / Nhóm B Xác nhận

1. **[Nhóm B / Mentor]** Dataset CAN Bus chính thức của SGOD là gì (tự thu thập, CICIoV2024, Car-Hacking, hay nguồn khác)? Đường dẫn/định dạng bàn giao cụ thể?
2. **[Nhóm B]** Danh sách cột thực tế gồm những trường nào? Có `timestamp` / `delta_t` không? Khi `dlc < 8`, các byte payload còn lại được padding như thế nào?
3. **[Nhóm trưởng / Mentor / A1]** Bài toán chính thức của SGOD là **Binary**, **Multiclass**, hay cả hai (Binary baseline + Multiclass)?
4. **[A1 / Nhóm Model]** Kiến trúc mô hình IDS dự kiến là tabular (MLP/DNN/Tree/Conv1D trên vector như R01 `Fed-CBNet`, R04 DNN) hay sequence 3D `(batch, seq_len, n_features)` (LSTM/BiLSTM theo cửa sổ trượt thời gian)?
5. **[A1 / Nhóm FL]** Khi triển khai Federated Learning trên nhiều client (non-IID), việc chuẩn hóa feature sẽ dùng `fixed domain scaling` (không cần đồng bộ thống kê) hay `federated mean/var` trước vòng training?
6. **[A3 Reviewer]** Định dạng artifact đầu ra của A2 (`X.npy`/tensor `float32`, `y.npy`/`int64`, `.joblib` + `.meta.json`) đã khớp với kỳ vọng của module Training/FL chưa?
