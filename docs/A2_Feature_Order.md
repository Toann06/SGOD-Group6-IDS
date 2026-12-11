# A2 – FEATURE ORDER SPECIFICATION (ĐẶC TẢ THỨ TỰ FEATURE)

- **Schema Version**: `0.1.0-mock` (`PROPOSED / MOCK – CHƯA CHỐT`)
- **Single Source of Truth**: [feature_config.py](../src/a2_input_spec/feature_config.py)
- **REQ liên quan**: `REQ-01`

---

## 1. Tại sao Feature Order Bắt buộc Phải Cố định trong FL-IDS?

1. **Tính nhất quán giữa Training và Inference**: Mô hình học sâu/ML nhận vector số theo vị trí chỉ số `0 .. n_features - 1`, không đọc tên cột. Nếu thứ tự cột CSV đầu vào bị đảo khi inference hoặc giữa các máy client khác nhau, tensor đầu vào sẽ bị sai ngữ nghĩa hoàn toàn dù shape vẫn khớp.
2. **Tính nhất quán trong Federated Learning (`R01` tr. 24–28; `R02` tr. 8; `R03` tr. 6–7; `R04` tr. 12–13)**:
   - Trong FedAvg (`R01`, `R04`), trọng số lớp đầu vào của các client được cộng trung bình theo từng phần tử tọa độ.
   - Trong cơ chế tính khoảng cách trọng số phát hiện poisoning (`R02` tr. 8, flatten thành vector 1D) và kiểm chứng integrity bằng `SHA-256` (`R03` tr. 7; `R04` Eq. 22 tr. 12), mọi client phải chia sẻ **chính xác cùng kiến trúc tensor đầu vào** (`schema_version` + `FEATURE_ORDER`).

---

## 2. Danh sách Feature Order Chuẩn hóa (`0.1.0-mock` – `PROPOSED / MOCK`)

Nguồn duy nhất được định nghĩa dưới dạng `tuple[str, ...]` bất biến trong `src/a2_input_spec/feature_config.py`:

```python
FEATURE_ORDER = (
    "can_id",
    "dlc",
    "data_0",
    "data_1",
    "data_2",
    "data_3",
    "data_4",
    "data_5",
    "data_6",
    "data_7",
)
```

| Index | Tên Feature | Vai trò | Nguồn tham khảo | Trạng thái |
|---|---|---|---|---|
| `0` | `can_id` | CAN Arbitration ID (decimal) | R01 tr. 7, 20 | `PROPOSED / MOCK` |
| `1` | `dlc` | Data Length Code (`0..8`) | R01 tr. 7–8 (Fig. 1) | `PROPOSED / MOCK` |
| `2` | `data_0` | Payload Byte 0 | R01 tr. 20 | `PROPOSED / MOCK` |
| `3` | `data_1` | Payload Byte 1 | R01 tr. 20 | `PROPOSED / MOCK` |
| `4` | `data_2` | Payload Byte 2 | R01 tr. 20 | `PROPOSED / MOCK` |
| `5` | `data_3` | Payload Byte 3 | R01 tr. 20 | `PROPOSED / MOCK` |
| `6` | `data_4` | Payload Byte 4 | R01 tr. 20 | `PROPOSED / MOCK` |
| `7` | `data_5` | Payload Byte 5 | R01 tr. 20 | `PROPOSED / MOCK` |
| `8` | `data_6` | Payload Byte 6 | R01 tr. 20 | `PROPOSED / MOCK` |
| `9` | `data_7` | Payload Byte 7 | R01 tr. 20 | `PROPOSED / MOCK` |

- Tổng số feature: `n_features = 10` (`MOCK`).
- Các cột bị cấm xuất hiện trong `FEATURE_ORDER`: `label` (`LABEL_COLUMN`) và `timestamp`, `record_id`, `source_node` (`LEAKAGE_COLUMNS`).

---

## 3. Cơ chế Đảm bảo Độc lập với Thứ tự CSV / Dictionary và Kiểm tra Lỗi

Để đáp ứng đầy đủ yêu cầu của A2.2:

1. **Single Source of Truth**:
   - `FEATURE_ORDER` chỉ được khai báo tại `src/a2_input_spec/feature_config.py` thông qua `FeatureSpec`.
   - Cả `IDSPreprocessingPipeline.fit(...)`, `transform_batch(...)`, `transform_single(...)`, và `tensor_validation.py` đều đọc từ cùng `FeatureSpec` hoặc metadata lưu kèm trong preprocessing artifact.
2. **Không phụ thuộc thứ tự đọc CSV hay thứ tự key dictionary**:
   - Khi nhận đầu vào dạng `dict` (single sample) hoặc `pd.DataFrame` (CSV có cột xáo trộn, ví dụ `["data_7", "can_id", ...]`), hàm chuẩn hóa đầu vào `align_dataframe_to_feature_order(df, spec, strict_order=...)` luôn:
     - Kiểm tra **đủ tất cả feature bắt buộc** -> phát hiện **thiếu feature** (`MissingFeaturesError`).
     - Kiểm tra **không chứa cột thừa ngoài danh sách cho phép** (hoặc phát hiện cột `label` lọt vào input khi inference -> `DataLeakageError` / `ExtraFeaturesError`).
     - Hỗ trợ 2 chế độ:
       - `strict_order=True`: Bắt buộc danh sách cột đầu vào phải khớp **đúng từng vị trí** `list(df.columns) == list(FEATURE_ORDER)`; nếu sai thứ tự sẽ báo `FeatureOrderError` ngay lập tức (dùng trong unit test hoặc kiểm tra hợp đồng giao tiếp nghiêm ngặt).
       - `strict_order=False` (chế độ nạp dữ liệu linh hoạt): Sau khi xác nhận không thiếu/không dư feature (trừ metadata/label được tách riêng trước), pipeline chủ động chọn `df[list(spec.feature_order)]` để **ép lại đúng thứ tự `FEATURE_ORDER`**, đảm bảo không bao giờ phụ thuộc thứ tự cột trong CSV hay thứ tự key trong dict Python.
3. **Kiểm tra chéo Artifact Version**:
   - Khi lưu preprocessing artifact (`joblib` + JSON sidecar), pipeline ghi kèm `schema_version` và `feature_order` chính xác.
   - Khi nạp artifact để inference, nếu `artifact.schema_version != spec.schema_version` hoặc `artifact.feature_order != spec.feature_order`, hệ thống ném `ArtifactCompatibilityError`.

---

## 4. Quy trình Cập nhật Khi Nhóm B Bàn giao Schema Thật

Khi nhóm B bàn giao dataset chính thức:
1. Tạo một `FeatureSpec` mới (ví dụ `SGOD_CAN_FEATURE_SPEC_V1`, `schema_version="1.0.0"`) trong `src/a2_input_spec/feature_config.py`.
2. Cập nhật trạng thái từ `MOCK` / `PROPOSED` sang `CONFIRMED` sau khi được A1/nhóm trưởng/Mentor phê duyệt.
3. Re-fit toàn bộ preprocessing artifact với `schema_version="1.0.0"` và chạy lại bộ `pytest` để kiểm chứng tương thích.
