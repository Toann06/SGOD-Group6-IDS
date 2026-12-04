# A2 – INPUT TENSOR SPECIFICATION (ĐẶC TẢ TENSOR ĐẦU VÀO MÔ HÌNH IDS)

- **Schema Version**: `0.1.0-mock` (`PROPOSED / MOCK – CHƯA CHỐT`)
- **Implementation**: [preprocessing.py](../src/a2_input_spec/preprocessing.py), [tensor_validation.py](../src/a2_input_spec/tensor_validation.py)
- **REQ liên quan**: `REQ-01`

---

## 1. Kiến trúc Luồng Chuyển đổi Raw Data -> Input Tensor (Tương thích Architecture v2)

```text
Raw CAN Dataset / Stream Sample (CSV / DataFrame / Dict)
        │
        ▼
[1] Schema & Dtype Validation (src/a2_input_spec/schema.py)
    - Kiểm tra rỗng, thiếu cột, dư cột, kiểu dữ liệu, miền giá trị
    - Chặn label/leakage columns (timestamp, record_id, source_node)
        │
        ▼
[2] Feature Selection & Deterministic Feature Order (src/a2_input_spec/feature_config.py)
    - Trích xuất đúng FEATURE_ORDER (0..9, n_features=10 [MOCK])
    - Không phụ thuộc thứ tự cột CSV hoặc thứ tự dict
        │
        ▼
[3] Cleaning & Split-Safe Preprocessing (src/a2_input_spec/preprocessing.py)
    - Xử lý missing (drop hoặc train-fitted median) & duplicate policy
    - Tách nhãn y qua LabelMapper (Binary {0,1} hoặc Multiclass {0..C-1})
    - Chia Train / Val / Test (stratified) TRƯỚC khi fit scaler
    - Fit StandardScaler (hoặc MinMaxScaler) CHỈ trên X_train
        │
        ▼
[4] Input Tensor & Shape/Dtype Validation (src/a2_input_spec/tensor_validation.py)
    - X_tensor: np.ndarray, dtype=float32, shape=(batch_size, n_features)
    - y_tensor: np.ndarray, dtype=int64,   shape=(batch_size,)
    - Kiểm tra finite (không NaN / Inf)
        │
        ▼
[5] IDS Model (Local Client / Global FL Model)
    - Lưu/nạp preprocessing artifact (.joblib + metadata .json) có version check
```

---

## 2. Đặc tả Tensor Shape và Dtype

### 2.1. Dạng Tabular Mặc định (`PROPOSED` cho Phase đầu / MLP / Tabular Classifier / Tree-based)

> **[AI ANALYSIS] Tại sao chọn Tabular 2D `(batch_size, n_features)` làm dạng chuẩn ban đầu?**
> - Trong thư viện nghiên cứu, **R01** dùng 2 hướng: `Fed-DLSTM` yêu cầu đầu vào chuỗi thời gian (Section 3.3, tr. 20 & Fig. 4 tr. 22), trong khi `Fed-CBNet` trong R01 Fig. 5 (tr. 23) nhận đầu vào dạng vector `(features,)` rồi reshape nội bộ thành `(features, 1)` để đưa qua `Conv1D`. **R04** (tr. 18) dùng mạng DNN trực tiếp trên vector đặc trưng `(n_features,)` với các lớp Dense (128, 64, Softmax). **R03** (tr. 7) dùng vector tổng hợp cho XGBoost và chuỗi độ dài $T=10$ cho LSTM/Transformer.
> - Hiện tại nhóm B **chưa bàn giao dataset thật** và nhóm chưa chốt kiến trúc model (`D-06` đang `OPEN`) hay có thu thập dữ liệu theo chuỗi thời gian liên tục hay không. Do đó, **không tự mặc định sequence model** mà chuẩn hóa tensor nền tảng ở dạng **2D tabular** tương thích mọi mô hình cơ sở (Logistic Regression, Random Forest, XGBoost, MLP/DNN, Autoencoder, hoặc reshape sang `(batch, n_features, 1)` như R01 Fig. 5), đồng thời hỗ trợ tùy chọn chuyển đổi sang sequence 3D **chỉ khi kiến trúc yêu cầu và dữ liệu có thứ tự thời gian xác nhận**.

| Chế độ đầu vào | Tensor Shape (`X`) | Dtype (`X`) | Shape (`y` nếu có) | Dtype (`y`) | Khi nào sử dụng | Trạng thái |
|---|---|---|---|---|---|---|
| **Single Sample (Vector 1D)** | `(n_features,)` — với mock là `(10,)` | `float32` | scalar `()` hoặc `(1,)` | `int64` | API inference từng mẫu đơn lẻ trước khi batching (`transform_single(..., squeeze=True)`). | `PROPOSED / MOCK` |
| **Single Sample (2D Batch=1)** | `(1, n_features)` — với mock là `(1, 10)` | `float32` | `(1,)` | `int64` | Chuẩn phổ biến cho `model.predict(X)` trong scikit-learn, PyTorch, TensorFlow. | `PROPOSED / MOCK` |
| **Batch Input (2D)** | `(batch_size, n_features)` — với mock là `(B, 10)` | `float32` | `(batch_size,)` | `int64` | Training, Validation, Test và Batch Inference. | `PROPOSED / MOCK` |
| **Sequence Input (3D – Optional)** | `(batch_size, sequence_length, n_features)` | `float32` | `(batch_size,)` | `int64` | **Chỉ dùng** nếu nhóm chốt kiến trúc tuần tự (LSTM/GRU/BiLSTM/Transformer như R01 `Fed-DLSTM` hoặc R03 LSTM) và dataset đảm bảo thứ tự thời gian liên tục. | `OPEN` (tùy chọn có kiểm tra trong `tensor_validation.py`) |

### 2.2. Quy chuẩn Kiểu dữ liệu (`dtype`)
- **Feature Tensor `X`**: `numpy.float32` (tiết kiệm 50% RAM/băng thông so với `float64`, tương thích trực tiếp PyTorch `torch.float32`, TensorFlow `tf.float32`, và ONNX/scikit-learn).
- **Label Tensor `y`**: `numpy.int64` (tương thích trực tiếp `torch.nn.CrossEntropyLoss`, `sklearn` metrics, và `SparseCategoricalCrossentropy`; có thể cast sang `float32` cho `BCEWithLogitsLoss` ở bài toán Binary nếu model output 1 logit).

---

## 3. Xử lý Numerical, Categorical và Normalization

1. **Numerical Features**: Toàn bộ 10 feature trong `0.1.0-mock` (`can_id`, `dlc`, `data_0..data_7`) là số nguyên không âm. Khi vào pipeline, chúng được ép về `float32` và chuẩn hóa bằng Scaler.
   - *Lưu ý kỹ thuật về `can_id` (`OPEN`)*: Trong `R01` (Section 3.2 tr. 20), tác giả chuẩn hóa `ID` cùng `DATA_0..DATA_7` bằng `StandardScaler`. Tuy nhiên về bản chất giao thức CAN, `can_id` là mã định danh phân loại/ưu tiên (rời rạc) chứ không mang ý nghĩa đại lượng tuyến tính liên tục. Nếu dataset thật có tập `can_id` cố định theo xe, nhóm A/B cần cân nhắc giữa `StandardScaler` (như R01) hoặc `Embedding / Frequency encoding` (như các nghiên cứu CAN khác) ở vòng Architecture v2 (`OPEN`).
2. **Categorical Features**:
   - Schema `0.1.0-mock` **không có feature phân loại dạng chuỗi** (`categorical_features = ()`), do đó **không tạo bước One-Hot Encoding giả**.
   - Pipeline vẫn thiết kế slot mở rộng `categorical_features` (nếu schema thật của nhóm B có cột như `protocol_type` hoặc `flag`, sẽ dùng `OneHotEncoder(handle_unknown="ignore")` fit trên `train`).
3. **Normalization / Scaling**:
   - Hỗ trợ 2 phương pháp có căn cứ từ thư viện:
     - `StandardScaler` ($z = (x - \mu) / \sigma$, mean=0, std=1): tham chiếu **R01** (Section 3.2 tr. 20) và **R03** (Section VI-A tr. 7). Phù hợp khi mô hình là MLP/DNN/LSTM và dữ liệu có độ lệch chuẩn ổn định.
     - `MinMaxScaler` (đưa về $[0, 1]$): tham chiếu **R02** (Section V-B tr. 10) và **R04** (Eq. 13 tr. 9). Phù hợp với Autoencoder dùng `tanh`/`sigmoid` hoặc dữ liệu bounded như byte `[0, 255]`.
   - Mặc định đề xuất cho SGOD: `StandardScaler` (`PROPOSED`), có thể đổi qua tham số `scaler_type="minmax"`.

---

## 4. Chống Data Leakage & Thống nhất Artifacts Training / Inference

1. **Quy tắc fit/transform**:
   - Bước chia dữ liệu (`Train / Validation / Test` – ví dụ 70/15/15 hoặc 80/10/10, stratified theo nhãn `y`) **luôn chạy trước**.
   - `scaler.fit(X_train)` **chỉ chạy trên tập train**.
   - `X_val`, `X_test`, và dữ liệu inference mới chỉ gọi `scaler.transform(...)`.
2. **Artifacts được lưu trữ (`src/a2_input_spec/preprocessing.py`)**:
   - `<artifact_name>.joblib`: chứa `scaler` đã fit, `label_mapper`, cấu hình `task_mode`, `scaler_type`, `missing_strategy`, `duplicate_strategy`, và `feature_spec`.
   - `<artifact_name>.meta.json`: file JSON dễ đọc cho con người và các module khác (A1/FL/Blockchain) kiểm tra mà không cần unpickle:
     - `schema_version`
     - `feature_order`
     - `n_features`
     - `task_mode` (`binary` / `multiclass`)
     - `num_classes`
     - `label_mapping`
     - `scaler_type`
     - `scaler_params_summary` (mean/scale hoặc min/max)
     - `created_at_utc`
3. **Kiểm tra chéo khi Inference**:
   - Trước khi trả về tensor, `transform_*` đối chiếu `schema_version` và `feature_order` của artifact với cấu hình hiện hành. Nếu lệch phiên bản hoặc lệch thứ tự feature, pipeline từ chối chạy và báo lỗi rõ ràng.

---

## 5. Lưu ý Tích hợp Federated Learning (`OPEN` – Cần nhóm xác nhận)

**[AI ANALYSIS]** Trong kịch bản Federated Learning thật (khi mỗi vehicle/gateway chỉ giữ dữ liệu cục bộ, không gửi dữ liệu thô về server):
- Nếu dùng `StandardScaler` fit cục bộ tại mỗi client, $\mu_k, \sigma_k$ giữa các client có thể khác nhau (non-IID).
- Giải pháp tương thích FL cần chốt với nhóm FL/A1 (`OPEN`):
  1. **Bounded domain scaling cố định** (ví dụ chia cố định `data_i / 255.0`, `dlc / 8.0`, `can_id / 2047.0` — hoàn toàn không cần chia sẻ thống kê giữa các client, không rò rỉ thông tin phân phối dữ liệu), **HOẶC**
  2. **Federated statistics aggregation**: mỗi client tính tổng cục bộ $(\sum x, \sum x^2, n_k)$ để server tổng hợp $\mu, \sigma$ toàn cục trước vòng 1 mà không gửi raw data.
- Hiện tại ở A2, pipeline chuẩn hỗ trợ fit scaler chuẩn trên train split (phục vụ đánh giá tập trung và mô phỏng local node); quyết định chuẩn hóa phân tán trong FL được ghi nhận ở trạng thái `OPEN` trong `A2_Technical_Decisions.md`.
