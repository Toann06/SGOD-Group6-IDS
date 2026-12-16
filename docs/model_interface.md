# SGOD-P2-W05-A1 · MODEL INTERFACE SPECIFICATION (`model_interface.md` v1.0)

| Thuộc tính | Giá trị đặc tả |
|---|---|
| **Mã nhiệm vụ** | `P2-W5-A1` *(Giai đoạn 2 — Tuần 5, cổng khóa kỹ thuật `17/12/2026`, review tích hợp tới `19/12/2026`)* |
| **Phiên bản tài liệu** | **`v1.0`** *(Technical Lock — `15/12/2026`; kế thừa và hợp nhất bản `docs/model_interface.md` Tuần 4 ghi nhãn `v1.0-draft-aligned` trong `PR #26`, được tham chiếu là `v1.0.2` trong bảng phân công Tuần 5)* |
| **Chủ sở hữu & Phối hợp** | Owner **A1:** Nguyễn Quốc Việt · Đối tác kỹ thuật: **A2** (Trương Trọng Tấn), **A3** (Trúc Ngân), **B2/B3** (Local DataLoader / FL Client), **C1/C2/C3** (Pipeline / FL Server / Serialization) |
| **Trạng thái chung** | **`TECHNICAL_LOCK_PENDING_MENTOR`** *(Khóa giao diện kỹ thuật đa hồ sơ cho Tuần 5; các quyết định cuối cùng của Mentor về kiến trúc `D-02`, hồ sơ chính thức `DEC-007`, chế độ nhãn `DEC-003` và độ dài chuỗi `DEC-009` vẫn giữ trạng thái `PENDING_MENTOR`)* |
| **Tài liệu & Mã nguồn tham chiếu** | `PR #26` (`P2-W4-A1`), `PR #23` (`P2-W4-A2`), `PR #29` (`P2-W4-C2`), `PR #32` (`P2-W4-C3`), `PR #33` (`P2-W5-B2`), `PR #34` (`P2-W5-A3`), `PR #35` (`P2-W5-A2`), `docs/fl_contract.md`, `src/fl/contracts.py` |

---

## 1. Mục đích, Phạm vi và Phân tách Phần Khóa Kỹ thuật vs Phần Chờ Duyệt

Tài liệu này là **hợp đồng giao diện kỹ thuật thống nhất (`v1.0`)** giữa tầng dữ liệu/tiền xử lý (`C1/B2/A2/B3`), mô hình học sâu IDS (`A2/A3/A4`), hệ thống Học liên kết (`B3 Flower Client` ↔ `C2 FLServer`) và lớp tuần tự hóa/băm toàn vẹn (`C3 sgod-torch-bin-v1`).

> [!IMPORTANT]
> **Nguyên tắc kỷ luật A1:** Bản khóa kỹ thuật `v1.0` đồng bộ tuyệt đối giao diện giữa `A ↔ B ↔ C` cho các hồ sơ đã triển khai (`18f`, `23f`, `22f`), nhưng **không** tự ý chốt thay Mentor kiến trúc cuối cùng (`MLP` vs `1D-CNN` vs `Hybrid CNN-BiLSTM`), hồ sơ đặc trưng duy nhất (`18f` vs `23f` vs `22f`), hay chế độ nhãn cuối cùng (`multiclass` vs `binary`).

| Thành phần hợp đồng | Trạng thái (`15/12/2026`) | Ghi chú đồng bộ liên nhóm |
|---|---|---|
| Tensor `X` `float32` `(B, F)` / `(B, L, F)`, `y` `int64` `(B,)`, `logits` `float32` `(B, C)` | **`LOCKED_CONTRACT`** | Đồng bộ giữa `A2` (`w04_a2`, `w05_a2`), `A3`, `A4`, `C1`, `C2`. |
| 3 hồ sơ đặc trưng đa hình (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`) | **`LOCKED_MULTI_PROFILE`** *(lựa chọn cuối: `PENDING_MENTOR — DEC-007`)* | `W05-A2` đã khóa checkpoint thật cho `23f` & `22f`; `W04-A2` giữ `18f` legacy; `B2 W05` hiện xuất `18f` (dùng cầu nối `transform_18f_stream_to_profile()` để sang `23f/22f`). |
| Quy chuẩn checkpoint `.pt` + `.meta.json` (`weights_only=True`, `checkpoint_frozen=True`) | **`LOCKED_CONTRACT`** | Xác thực qua `models.w05_a2.mlp_model.verify_checkpoint()` và tương thích ngược `W4-C2 FLServer`. |
| Chuẩn tuần tự hóa nhị phân `sgod-torch-bin-v1` & thứ tự khóa `state_dict` | **`LOCKED_WITH_BRIDGE`** | `C3` giải mã khóa theo thứ tự bảng chữ cái còn `C2` yêu cầu thứ tự đăng ký PyTorch; bắt buộc gọi `reorder_state_dict_for_model()` ở cầu `C3 → C2`. |
| Kiến trúc cuối cùng (`D-02`), bài toán nhãn (`DEC-003`), chuỗi `L` (`DEC-009`) | **`PENDING_MENTOR`** | Giữ giao diện đa hình sẵn sàng nâng cấp `1D-CNN / LSTM` ở Tuần 6. |

---

## 2. Kiến trúc Mô hình & Quy ước Phiên bản (`D-02: PENDING_MENTOR`)

### 2.1. Danh mục kiến trúc theo lộ trình Giai đoạn 2
Hệ thống mô hình IDS kế thừa `torch.nn.Module`, tách biệt `model_id`, `model_version` và `input_mode`:

| `model_id` | Giai đoạn | `input_mode` | Trạng thái triển khai (`15/12/2026`) |
|---|---|---|---|
| `mlp_baseline` (`CFG-0`) | Tuần 4–5 | `"frame_2d"` `(B, F)` | **Đã triển khai & xác thực thật** (`W04 18f`, `W05 23f/22f`); duyệt cuối `PENDING_MENTOR` |
| `cnn_1d` | Tuần 6 | `"frame_2d"` hoặc `"sequence_3d"` `(B, L, F)` | Dự kiến Tuần 6 (`PENDING_MENTOR — D-02`) |
| `hybrid_cnn_bilstm` / `lstm` | Tuần 6 | `"sequence_3d"` `(B, L, F)` | Dự kiến Tuần 6 (`PENDING_MENTOR — D-02`) |

### 2.2. Hợp đồng `MLPBaseline` Tuần 5 (`models/w05_a2/mlp_model.py`)
- **Kiến trúc chuẩn hóa:** `hidden_dims = [128, 64]`, `norm_type = "layernorm"`, `activation = "relu"`, `dropout = 0.2`, đầu ra tuyến tính `classifier.weight/bias` kích thước `(5, 64)` và `(5,)` (tổng `10` tensor tham số `float32`).
- **Quy tắc `forward(x)`:**
  - Đầu vào `x`: `torch.float32`, shape `(B, F)` với `B >= 1`, `F ∈ {18, 22, 23}`, `100%` hữu hạn (`0 NaN`, `0 ±Inf`), đúng `feature_order`.
  - Đầu ra: **raw `logits`** `torch.float32`, shape `(B, C)` (`C = 5`), **không** nhúng `Softmax`/`Sigmoid` trong `forward()`.
  - Quy đổi xác suất ngoài `forward()`: `probs = torch.softmax(logits, dim=-1)`, `y_pred = torch.argmax(probs, dim=-1)`, `P(Attack) = 1.0 - probs[:, 0]` (chỉ số `0` luôn là `"normal"`).
  - Khi suy luận/đánh giá: bắt buộc gọi `model.eval()` và `torch.no_grad()`.
- **Quy ước đánh số phiên bản `model_version` (`MAJOR.MINOR.PATCH`):**
  - **Ngoại lệ đa hồ sơ (`Multi-Profile Parameterization`):** Trong phạm vi cùng một họ kiến trúc tham số hóa hỗ trợ nhiều `feature_profile` (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`), cả ba checkpoint `MLPBaseline` giữ cùng `model_version = "1.0.0"` và **phân biệt tuyệt đối bằng `model_signature` (SHA-256)** cùng `feature_profile`/`feature_order`.
  - Tăng `MAJOR`: Phá vỡ hợp đồng giao diện hoặc chuyển sang họ kiến trúc khác (ví dụ nâng cấp từ `mlp_baseline` sang `cnn_1d` / `hybrid_cnn_bilstm` ở Tuần 6) hoặc thay đổi ý nghĩa lớp đầu ra (`class_order` / `num_classes`).
  - Tăng `MINOR`: Bổ sung metadata tương thích ngược hoặc tinh chỉnh hyperparameter không đổi cấu trúc `state_dict`.
  - Tăng `PATCH`: Sửa lỗi không đổi cấu trúc tham số.

---

## 3. Hợp đồng Tensor Input / Output & Chính sách Chuẩn hóa (`Scaler Policy`)

### 3.1. Quy chuẩn Tensor giữa DataLoader (`C1/B2/A2`), Model và Evaluator (`A3/A4`)

| Tensor | Chế độ | Shape bắt buộc | `dtype` | Ràng buộc bắt buộc |
|---|---|---|---|---|
| **Input `X` (Frame)** | `frame_2d` | `(B, F)` | `float32` | `B >= 1`, `F = n_features`, `100%` hữu hạn; kiểm tra miền giá trị thô (raw domain) **trước** khi scale, tuyệt đối không áp miền raw lên tensor đã chuẩn hóa |
| **Input `X` (Chuỗi)** | `sequence_3d` | `(B, L, F)` | `float32` | `B >= 1`, `L >= 1`, `F = n_features`, `100%` hữu hạn; cửa sổ nhân quả không vượt ranh giới split/file/segment/`gap > 1.0s` (nếu dùng `Conv1d`, mô hình tự `x.transpose(1, 2)` trong `forward()`) |
| **Target `y`** | Cả hai | `(B,)` | `int64` | `0 <= y < C`; chế độ `sequence_3d` lấy nhãn khung cuối `t` trong `[t-L+1 .. t]` |
| **Output `logits`** | Cả hai | `(B, C)` | `float32` | `100%` hữu hạn, không chứa `Softmax` |
| **Output `probs`** | Eval / Inference | `(B, C)` | `float32` | `0.0 <= p <= 1.0`, `sum(p, dim=-1) ≈ 1.0` (`atol = 1e-5`) |

### 3.2. Chính sách `scaler_policy` theo từng hồ sơ

| `feature_profile` | Shape | `scaler_policy` | Quy tắc áp dụng bắt buộc | Trạng thái |
|---|---|---|---|---|
| **`hcrl_frame_18`** | `(B, 18)` | `PENDING_MENTOR` *(checkpoint W04)* | Giữ nguyên giá trị khung gốc; **không** tự áp scaler của W05 lên checkpoint W04 | Legacy W04 (đã xác thực) |
| **`b2_baseline_a_23`** | `(B, 23)` | `train_only_standard_scaler` | Fit `mean/std` **duy nhất trên Train**; tái sử dụng `scaler_stats` từ `.meta.json` 23f cho Val/Test/Client | W05 Baseline-A |
| **`b2_baseline_b_22`** | `(B, 22)` | `train_only_standard_scaler` | Fit `mean/std` **duy nhất trên Train**; tái sử dụng `scaler_stats` từ `.meta.json` 22f cho Val/Test/Client | W05 Baseline-B |

- **Cổng kiểm định trước khi áp dụng `scaler_stats`:**
  1. Xác nhận `scaler_stats.policy == "train_only_standard_scaler"` và `scaler_stats.feature_profile == meta["feature_profile"]`.
  2. Xác nhận `len(mean) == len(std) == n_features`, mọi phần tử hữu hạn (`finite`) và mọi `std > 0`.
  3. **Cấm** fit lại scaler trên Val/Test/Client inference và **cấm** scale hai lần (*double scaling*).

---

## 4. Feature Dimensions, Thứ tự Cột và Định danh Bản ghi (`Identity`)

### 4.1. Thứ tự cột bắt buộc (`models/w05_a2/feature_profiles.py`)

| `feature_profile` | `F` | Thứ tự cột chính xác (`feature_order`) | Ghi chú kỹ thuật |
|---|---:|---|---|
| **`hcrl_frame_18`** | **18** | `can_id_int`, `dlc`, `data_0..7`, `payload_mask_0..7` | Hồ sơ khung đơn W04; `B2 W05 LocalClientDataset` hiện xuất 18f |
| **`b2_baseline_a_23`** | **23** | 18 cột của `hcrl_frame_18` + `inter_arrival_time`, `global_iat`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat` | 5 đặc trưng thời gian thuần nhân quả (cửa sổ nửa mở `(t-1.0, t]`, `ddof=1`, reset khi đổi `source_file` hoặc `gap > 1.0s`) |
| **`b2_baseline_b_22`** | **22** | 23 cột của `b2_baseline_a_23` **loại bỏ duy nhất cột đầu `can_id_int`** | Vẫn còn các đặc trưng timing tính theo `CAN ID`; chỉ đo tác động bỏ **cột ID trực tiếp**, **không** gọi là hoàn toàn *ID-independent* |
| **`mock_10`** | **10** | `can_id`, `dlc`, `data_0..7` | Chỉ dùng cho unit test hồi quy |

- **Cầu nối `B2 (18f) → A2 (23f/22f)`:** `models.w05_a2.feature_profiles.transform_18f_stream_to_profile(x_18, timestamps, source_files, feature_profile, scaler_stats)` đã có sẵn trong `PR #35`; `B2/B3` cần cấp `timestamps` và `source_files` đúng thứ tự hàng khi gọi.
- **Cột cấm rò rỉ (`12+` cột):** `timestamp`, `flag_raw`, `label`, `attack_type`, `mapped_label`, `source_file`, `source_line`, `label_provenance`, `segment_id`, `record_id`, `source_node`, `extra_field`, `split`, `is_shared_tail` tuyệt đối **không** được đưa vào tensor `X`.
- **Quy tắc `DLC`:** Với `i < dlc`, byte phải nằm trong `[0..255]` (`payload_mask_i = 1.0`, `within_dlc_missing_policy = "reject"`); với `i >= dlc`, đệm `data_i = 0.0` và `payload_mask_i = 0.0`.

### 4.2. Quy ước Định danh Mẫu `(source_file, source_line)` & Trạng thái Thời gian
- Khóa định danh bản ghi chuẩn là cặp **`(source_file, source_line)`** với `source_line` đánh chỉ số **`0-based`** (tuyệt đối không đưa vào `X`).
- Khóa nén `int64` của `B2`: `(source_id << 32) | source_line` bắt buộc dùng bảng ánh xạ `source_id` thống nhất giữa `B1/B2/C1/A2`.
- **Không** thay đổi identity khi shuffle hoặc phân mảnh Client.
- **Lưu ý mở (`OPEN` cho Tuần 6):** Quy chuẩn đầy đủ yêu cầu đặt lại trạng thái thời gian tại ranh giới `split`, `source_file`, `segment`, `gap > 1.0s` và **dòng không liên tiếp (`source_line` gap)**. Hiện `build_causal_23_and_22_features()` của `W05-A2` nhận `(x_18, timestamps, source_files)` nên mới reset theo `source_file` và `gap > 1.0s` (phù hợp lát cắt liên tục vật lý 100k của Tuần 5); việc hỗ trợ tham số `source_line` để reset khi dòng bị nhảy cóc trên tập phân mảnh không liên tiếp được ghi nhận là **hạng mục mở cần chốt giữa `A2/B2/C2` ở Tuần 6**, không tuyên bố đã triển khai.

---

## 5. Label Mapping (`DEC-003: PENDING_MENTOR`)

| `task_mode` | `num_classes` | `class_order` (`int64`) | Ghi chú đồng bộ |
|---|---|---|---|
| **`multiclass`** *(mặc định W04–W05)* | **5** | `0: "normal"`, `1: "dos"`, `2: "fuzzy"`, `3: "gear"`, `4: "rpm"` | Giữ nguyên kích thước đầu ra `C = 5` và đúng thứ tự lớp kể cả khi Client Non-IID thiếu lớp |
| **`binary`** *(đối chứng)* | **2** | `0: "normal"`, `1: "attack"` | Chấp nhận alias `"Normal"/"Attack"` trong `report.json` của `C1/C2` |

- Giữ truy vết `label_provenance` để tách rõ bản ghi `observed` (cờ thật) với `inferred` (`normal_run_data.txt`).

---

## 6. `state_dict`, Tuần tự hóa `sgod-torch-bin-v1` và Giao diện FL (`G3/G4`)

1. **Chuẩn hóa Tensor:** Mọi tensor trong `state_dict` phải ở `device="cpu"`, `contiguous()`, `dtype=torch.float32`, `100%` hữu hạn (`torch.isfinite(t).all() == True`).
2. **Thứ tự khóa, Quy tắc `weights_sha256` & Cầu nối `C3 → C2`:**
   - `C2 FLServer` (`src/fl/validation.py`) yêu cầu `list(state_dict.keys())` đúng **thứ tự đăng ký tham số của PyTorch** (`model.state_dict().keys()`).
   - `C3` (`src/federated/serialization.py` / `src/fl/transport.py`) tuần tự hóa/giải mã theo **thứ tự tự điển bảng chữ cái** (`sorted(keys)`).
   - **Phân biệt hai loại mã băm (rất quan trọng):**
     - `state_dict_sha256` / `weights_sha256` mà `A2` và `C2` đối chiếu được tính bằng **hàm băm chuẩn hóa trên `state_dict` (`compute_state_dict_sha256`)**, **không** phải SHA-256 của khung byte đóng gói vận chuyển `C3` (`encode_client_update()`).
     - Thực nghiệm xác nhận nếu truyền SHA-256 của payload `C3` làm `weights_sha256`, `C2` từ chối với `WEIGHTS_HASH_MISMATCH`.
   - Do đó, mọi luồng `C3 decode → C2 submit_update` **bắt buộc**: (a) gọi `models.w05_a2.mlp_model.reorder_state_dict_for_model(decoded_sd, expected_keys)` để khôi phục thứ tự đăng ký PyTorch; và (b) giữ nguyên/tính `weights_sha256` theo hàm băm chuẩn hóa `A2/C2` trên `state_dict` đã khôi phục thứ tự.
3. **Buffers & LayerNorm:** Kiến trúc `MLPBaseline` dùng `LayerNorm` (không dùng `BatchNorm`), bảo đảm toàn bộ `10/10` mục trong `state_dict` đều là tham số huấn luyện `float32`, an toàn cho `FedAvg` trong môi trường Non-IID.
4. **Hợp đồng FL (`docs/fl_contract.md` & `src/fl/contracts.py`):**
   - Mỗi vòng FL chỉ cho phép **1 `model_signature`, 1 `feature_profile`, 1 `class_order` và 1 `scaler_stats`** đồng nhất trên toàn bộ Client.
   - `n_k` là **số mẫu huấn luyện hợp lệ thực tế** của Client (`weighted_loss_preserve_raw_nk`, cấm SMOTE/oversampling làm lệch `n_k`), không phải số lượt đi qua epoch (`n_k * local_epochs`).
   - Trạng thái thực tế (`15/12/2026`): `C2 FLServer` đã khởi tạo được gói `G3` từ cả 2 checkpoint `W05-A2` (`23f`, `22f`); tuy nhiên `B3 LocalSoftmaxClient` (W04 prototype linear mặc định `18f / 2` lớp — dù cấu hình được kích thước nhưng vẫn chỉ nhận đúng `2` mảng `[W, b]`) **chưa tương thích `MLPBaseline`** (`10` tensor, `5` lớp) nên luồng FL E2E `A2 ↔ B3 ↔ C2` vẫn đang **`BLOCKED`** cho đến khi `B3` nâng cấp adapter MLP (chi tiết xem `reports/a1/week05/A1_W05_Integration_PR_Review.md`).

---

## 7. Quy chuẩn Lưu, Tải và Kiểm tra Checkpoint `.pt` + `.meta.json`

### 7.1. Cặp tệp Checkpoint bắt buộc
1. `<checkpoint_name>.pt` — Chỉ lưu `state_dict` thuần (`OrderedDict[str, Tensor]` `float32` trên CPU).
2. `<checkpoint_name>.meta.json` — Sidecar JSON UTF-8 (LF) chứa đầy đủ siêu dữ liệu xác minh.

### 7.2. Schema chuẩn `v1.0` của `<checkpoint>.meta.json` (đồng bộ 100% với sidecar `W05-A2` thật)

- **Nhóm trường bắt buộc (Required Contract Fields):** `contract_version`, `weight_serialization_format`, `schema_version`, `model_interface_version`, `model_id`, `model_version`, `model_signature`, `input_mode`, `sequence_length`, `feature_profile`, `n_features`, `feature_order`, `scaler_policy`, `scaler_stats` *(bắt buộc non-null khi `scaler_policy == "train_only_standard_scaler"`; bằng `null` ở legacy W04 `PENDING_MENTOR`)*, `task_mode`, `num_classes`, `class_order`, `architecture_config`, `state_dict_keys`, `state_dict_shapes`, `state_dict_sha256`, `checkpoint_file`, `checkpoint_sha256`, `training_origin`, `round_id`, `epoch`, `seed`, `split_manifest_sha256`, `checkpoint_frozen`, `val_metrics` *(tối thiểu `loss`, `macro_f1`, `benign_fpr`, `n_samples`)*, `created_at_utc`.
- **Nhóm trường mở rộng / tùy chọn của `W05-A2` (Optional / Extended Fields):** `hidden_dims`, `norm_type`, `activation`, `dropout`, `serialization_format` *(alias đồng bộ `weight_serialization_format`)*, `is_mock_or_sample`, các trường chi tiết trong `val_metrics` (`accuracy`, `weighted_f1`, `per_class_recall`, `per_class_fnr`, `confusion_matrix`) và khối `extra` (`task`, `best_epoch`, `selection_rule`, `seeds_evaluated`).

*(Ví dụ minh họa dưới đây trích đối chiếu trực tiếp từ sidecar thật `checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json`, đã rút gọn mảng `mean/std` và `state_dict_shapes` cho gọn tài liệu)*:

```json
{
  "contract_version": "1.0.0",
  "weight_serialization_format": "sgod-torch-bin-v1",
  "schema_version": "1.0.0",
  "model_interface_version": "1.0.0",
  "model_id": "mlp_baseline",
  "model_version": "1.0.0",
  "model_signature": "c369136622b49c2459ae2f5c08ccedcca8ddc2c8d3eaca7b010b671e5c79d92a",
  "input_mode": "frame_2d",
  "sequence_length": null,
  "feature_profile": "b2_baseline_a_23",
  "n_features": 23,
  "feature_order": ["can_id_int", "dlc", "data_0", "...", "rolling_std_iat"],
  "scaler_policy": "train_only_standard_scaler",
  "scaler_stats": {
    "policy": "train_only_standard_scaler",
    "feature_profile": "b2_baseline_a_23",
    "mean": ["<23 finite floats>"],
    "std": ["<23 positive finite floats>"]
  },
  "task_mode": "multiclass",
  "num_classes": 5,
  "class_order": ["normal", "dos", "fuzzy", "gear", "rpm"],
  "hidden_dims": [128, 64],
  "norm_type": "layernorm",
  "activation": "relu",
  "dropout": 0.2,
  "architecture_config": {
    "in_features": 23,
    "num_classes": 5,
    "hidden_dims": [128, 64],
    "dropout": 0.2,
    "norm_type": "layernorm",
    "activation": "relu",
    "model_id": "mlp_baseline",
    "model_version": "1.0.0",
    "input_mode": "frame_2d",
    "sequence_length": null,
    "schema_version": "1.0.0",
    "feature_profile": "b2_baseline_a_23",
    "feature_order": ["..."],
    "scaler_policy": "train_only_standard_scaler",
    "task_mode": "multiclass",
    "class_order": ["normal", "dos", "fuzzy", "gear", "rpm"]
  },
  "serialization_format": "sgod-torch-bin-v1",
  "state_dict_keys": ["backbone.0.weight", "..."],
  "state_dict_shapes": {"backbone.0.weight": [128, 23]},
  "state_dict_sha256": "033a4e57e5cb16bc0f754e60327c027d1f78fd1f083cc805671a4898a0ca4cfc",
  "checkpoint_file": "mlp_b2_baseline_a_23_best.pt",
  "checkpoint_sha256": "474924b01b774f0f79f6de18d9a56a4ea47af62bfc349dfd72a563b50f454d21",
  "training_origin": "REAL",
  "is_mock_or_sample": false,
  "round_id": 0,
  "epoch": 4,
  "seed": 42,
  "split_manifest_sha256": "68e21aa393f3ecd007fade35b91a533341445b8d5d08bcb999874aa63f634619",
  "checkpoint_frozen": true,
  "val_metrics": {
    "n_samples": 12011,
    "loss": 0.025636861174370074,
    "accuracy": 0.9949213221213887,
    "macro_f1": 0.9897784438428385,
    "weighted_f1": 0.9949443816511135,
    "benign_fpr": 0.005342451116572284,
    "per_class_recall": {"normal": 0.99465755, "dos": 1.0, "fuzzy": 0.97804391, "gear": 1.0, "rpm": 1.0},
    "per_class_fnr": {"normal": 0.00534245, "dos": 0.0, "fuzzy": 0.02195609, "gear": 0.0, "rpm": 0.0},
    "confusion_matrix": [[9309, 27, 4, 19, 0], [0, 644, 0, 0, 0], [11, 0, 490, 0, 0], [0, 0, 0, 767, 0], [0, 0, 0, 0, 740]]
  },
  "created_at_utc": "2026-12-11T03:18:12Z",
  "extra": {
    "task": "SGOD-P2-W05-A2",
    "best_epoch": 4,
    "selection_rule": "max_val_macro_f1_tiebreak_min_val_loss",
    "seeds_evaluated": [42, 43, 44]
  }
}
```

### 7.3. Quy trình `verify_checkpoint(pt_path, require_frozen=True)` — Hợp đồng vs Hiện trạng Thực thi
1. **Existence Check *(Đã triển khai)*:** Tồn tại đủ `.pt` và `.meta.json`; thiếu 1 trong 2 → từ chối.
2. **Metadata & Consistency Check *(Một phần cần siết thêm ở A2/W06)*:**
   - **Đã triển khai trong `W05-A2`:** Kiểm tra khớp `feature_profile`, `n_features`, `feature_order`, `class_order`, `model_signature`, `architecture_config` và kiểm tra độ dài/finite/`std > 0` khi `scaler_stats` không phải `None`.
   - **Yêu cầu hợp đồng v1.0 chưa chặn triệt để trong `W05-A2` hiện tại (đã ghi nhận trong review):** Kiểm định độc lập cho thấy `verify_checkpoint()` hiện vẫn chấp nhận nếu `scaler_stats=None`, sai `scaler_stats.feature_profile` hoặc sai `scaler_policy` trên checkpoint `23f/22f`. Các bên tiêu thụ (`B3/A3/A4`) cần tự kiểm tra thêm 3 điều kiện này trước khi áp scaler cho đến khi `A2` siết trực tiếp trong `verify_checkpoint()`.
3. **Strict Freeze Gate *(Đã triển khai)*:** Khi `require_frozen=True`, `meta["checkpoint_frozen"]` phải đúng kiểu Python **`bool`** và bằng **`True`** (từ chối chuỗi `"true"`/`"false"` hoặc số nguyên `1`). Checkpoint tốt nhất của W05 (`seed 42` cho `23f`, `seed 44` cho `22f`) được chọn thuần theo `max val Macro-F1` (hòa xét `min val loss`), lưu và khóa `checkpoint_frozen=True` **trước** lần đánh giá Test đầu tiên.
4. **Safe Load (`weights_only=True`) *(Đã triển khai)*:** Nạp bằng `torch.load(pt_path, map_location="cpu", weights_only=True)`.
5. **Structure & Finiteness Check *(Đã triển khai)*:** Khớp `state_dict_keys`, `state_dict_shapes`, `dtype == torch.float32`, `100%` hữu hạn, `model.load_state_dict(sd, strict=True)`.
6. **Integrity Hash Check *(Đã triển khai)*:** Khớp `100%` cả `checkpoint_sha256` (hash tệp `.pt`) và `state_dict_sha256` (hash chuẩn hóa `A2/C2` trên `state_dict`).

---

## 8. Quy tắc Tương thích giữa các Client & Lưu ý Runtime Python

1. **Không lai ghép phiên bản/kiến trúc/profile:** Sai `model_id`, `model_version`, `model_signature`, `feature_profile` hoặc `feature_order` → từ chối ngay trước khi huấn luyện hoặc tổng hợp (`SIGNATURE_MISMATCH` / `VERSION_MISMATCH`).
2. **Không co giãn `num_classes` ở Client Non-IID:** Đầu ra luôn giữ nguyên `C = 5` theo `class_order` toàn cục.
3. **Đổi kiến trúc ở Tuần 6 (`MLP → 1D-CNN / LSTM`):** Bắt buộc cấp `task_id` mới hoặc tăng `MAJOR` của `model_version` và tạo `model_signature` mới; cấm ghi đè checkpoint `MLP`.
4. **Lưu ý tương thích Python 3.10:** Gói `W05-A1` (`tests/w05_a1/test_contract.py`) đạt kiểm tra cú pháp AST Python 3.10 và `ruff --target-version py310` (`0` lỗi). Các gói mới `W05-A2` và `W05-A3` đã chuyển sang `timezone.utc` (không dùng `datetime.UTC`), nhưng kiểm tra tĩnh không thay thế việc chạy thực tế trên runtime Python `3.10.11`. Riêng tệp legacy `models/w04_a2/mlp_baseline.py` hiện vẫn còn `from datetime import UTC` (cần Python `>= 3.11`), đã ghi nhận mở tại `reports/a1/week05/A1_W05_Integration_PR_Review.md` để thống nhất runtime hoặc vá tương thích cho `B2` (Python `3.10.11`).
