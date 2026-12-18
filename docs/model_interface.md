# SGOD-P2-W05-A1 — Model interface v1.0 (technical lock, pending approval)

Ngày 15/12/2026 — Owner A1: Nguyễn Quốc Việt. Phần W05 dưới đây thay thế các mô tả trạng thái triển khai W04 mâu thuẫn; đặc tả W04 còn lại được giữ làm nền. Không đồng nghĩa Mentor đã duyệt kiến trúc cuối cùng.

## W05 — Contract bàn giao B/C

| Profile | Input | Scaler | Trạng thái |
|---|---|---|---|
| hcrl_frame_18 | float32 (B,18) | checkpoint W04 ghi PENDING_MENTOR; không tự áp scaler W05 | legacy, checkpoint xác thực được |
| b2_baseline_a_23 | float32 (B,23) | train_only_standard_scaler, mean/std từ meta 23f | W05 baseline A |
| b2_baseline_b_22 | float32 (B,22) | train_only_standard_scaler, mean/std từ meta 22f | W05 baseline B |

Thứ tự 18f: can_id_int, dlc, data_0..7, payload_mask_0..7. 23f thêm inter_arrival_time, global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat theo đúng thứ tự. 22f bỏ duy nhất can_id_int khỏi 23f; vẫn có các đặc trưng timing theo CAN ID, không được gọi là hoàn toàn ID-independent. Nguồn: models/w05_a2/feature_profiles.py và checkpoint metadata.

MLP W05: hidden_dims [128,64], LayerNorm, ReLU, dropout 0.2; raw logits float32 (B,5), nhãn int64 (B,), class_order normal,dos,fuzzy,gear,rpm. B>=1; input hữu hạn, đúng feature_order; kiểm tra miền raw trước scaling, không áp miền raw lên tensor đã chuẩn hóa. Softmax bên ngoài forward. Không thay đổi thứ tự class khi client thiếu lớp.

API W05: models.w05_a2.mlp_model.verify_checkpoint(Path, require_frozen=True) trả (model, meta); kiểm tra hash file/state_dict, signature, dtype/shape, strict load. Dùng model.eval() và torch.no_grad() khi inference. Scaler fit trên train duy nhất, dùng lại mean/std đúng profile cho val/test/client; không fit lại ở inference, không scale hai lần. Kiểm tra scaler_stats.policy/profile, độ dài, finite và std>0 trước áp dụng. W05 checkpoint tốt nhất chọn max val macro-F1, tie-break min val loss; seed 42 (23f), 44 (22f). Không dùng test để chọn checkpoint.

Identity: (source_file, source_line) là khóa mẫu; source_line 0-based, không phải feature. B2 packed key int64 (source_id << 32) | source_line cần mapping source_id thống nhất. Không đổi identity khi shuffle/partition. Temporal state reset theo split/source/segment/gap >1s và dòng không liên tiếp; builder W05 hiện chỉ nhận timestamp/source_file nên reset source_line gap là blocker cần xác nhận, không tuyên bố đã triển khai. Không đưa label/provenance/identity vào X.

FL: G3/G4 theo docs/fl_contract.md và src/fl/contracts.py. Mỗi round chỉ dùng một signature/profile/class order/scaler; state_dict phải khớp key, shape, dtype, hash. n_k là số mẫu train hợp lệ, không phải số lượt qua epoch. B3 prototype linear chưa tương thích MLP; C2 khởi tạo G3 từ W05 checkpoint đã kiểm thử nhưng chưa chứng minh FL end-to-end. Xem w05_a1/review.md. Các quyết định Mentor về kiến trúc, profile cuối cùng, binary và sequence length vẫn pending.

---

## Đặc tả nền W04 (lịch sử)

# SGOD-P2-W4-A1 · MODEL INTERFACE SPECIFICATION (`model_interface.md`)

| Thuộc tính | Giá trị đặc tả |
|---|---|
| **Mã nhiệm vụ** | `P2-W4-A1` *(Giai đoạn 2 — Tuần 4, cổng khóa nội bộ `09/12/2026`, hạn ClickUp `13/12/2026`)* |
| **Phiên bản tài liệu** | `v1.0-draft-aligned` (`05/12/2026`) |
| **Chủ sở hữu & Phê duyệt** | Biên soạn & Điều phối: **A1** · Đối tác kỹ thuật: **A2** (IDS Input/Model), **A3** (Eval), **B3** (FL Client), **C2** (DataLoader/FL Server), **C3** (Hash/Serialization) |
| **Trạng thái chung** | **READY_FOR_REVIEW_WITH_OPEN_DECISIONS** *(Hợp đồng khung giao diện đã hoàn thiện; các lựa chọn kiến trúc, chiều đặc trưng chính và bài toán nhãn còn gắn `PENDING_MENTOR` / `PENDING_C2_B3`)* |
| **Tài liệu nền kế thừa** | `A1-W3-01 V1.1`, `A1-W3-02 V1.1`, `A2 v2.0 + Addendum v2.1` (`75f8886`), `A3 V1.1` (`PR #17`), `C1 W3` (`PR #14`), `C2 W3Dataset` (`PR #19`), `C3 hash_contract.md` (`Draft v0.2`, `PR #16`) |

---

## 1. Mục đích, Phạm vi và Phân tách Phần Cố định vs Phần Chờ Duyệt

Tài liệu này khóa **giao diện kỹ thuật chung (Interface Contract)** giữa tầng dữ liệu/tiền xử lý (`C1/C2/A2/B3`), mô hình học sâu IDS (`A2/A3`), hệ thống Học liên kết (`B3 Flower Client` ↔ `C2 Flower Server`) và lớp tuần tự hóa/băm toàn vẹn (`C3` — chuẩn bị Giai đoạn 3).

> [!IMPORTANT]
> **Nguyên tắc kỷ luật Giai đoạn 2:** A1 **không** tự ý chốt kiến trúc mô hình duy nhất (`MLP` vs `1D-CNN` vs `Hybrid CNN-BiLSTM`), không tự ý chốt một hồ sơ đặc trưng duy nhất (`18` vs `23` vs `22` chiều) hoặc thứ tự cột cuối cùng khi chưa có xác nhận chính thức từ Mentor và nhóm liên quan. Mọi mục chưa chốt được đánh dấu **`PENDING_MENTOR`** hoặc **`PENDING_C2_B3`**.

| Thành phần hợp đồng | Trạng thái hiện tại | Ghi chú quản trị |
|---|---|---|
| Kiểu dữ liệu tensor (`float32` / `int64`), hình dạng tổng quát `(B, F)` & `(B, L, F)`, đầu ra `logits` `(B, C)` | **LOCKED_CONTRACT** | Đồng bộ giữa `A2 tensor_validation.py`, `A3 Phase2Evaluator`, `C1 w3_c1.py`, `C2 W3Dataset`. |
| Kiến trúc mô hình chính thức (`MLP`, `1D-CNN`, `Hybrid CNN-BiLSTM`) | **`PENDING_MENTOR` (`D-02`)** | Hỗ trợ đa hình thông qua `model_id` / `input_mode`; không cứng hóa 1 kiến trúc trước khi chốt `D-02`. |
| Hồ sơ đặc trưng chính thức (`hcrl_frame_18` vs `b2_baseline_a_23` vs `b2_baseline_b_22`) | **`PENDING_MENTOR` (`DEC-007`)** + **`PENDING_C2_B3`** | `A2`/`A3` hỗ trợ đủ 3 profile; `C1 w3_c1.py` & `C2 W3Dataset` hiện mới xuất/đọc `hcrl_frame_18` (`18f`). |
| Độ dài cửa sổ chuỗi `L` cho `sequence_3d` | **`PENDING_MENTOR` / `PENDING_C2_B3` (`DEC-009`)** | `A2` minh họa `L=4` ở sanity check; `C2 W3Dataset` nhận tham số `sequence_length >= 1`. |
| Bài toán nhãn chính (`5` lớp vs `2` lớp) & `label_provenance` | **`PENDING_MENTOR` (`DEC-003`, `DEC-005`)** | Hợp đồng hỗ trợ cả `binary` (`C=2`) và `multiclass` (`C=5`) với `class_order` tường minh. |
| Chuẩn nhị phân `sgod-torch-bin-v1` (mức byte) | **`PENDING_C3_A2_A1`** *(hạn `13/12`, `P2-W4-C3`)* | Đã chốt cấu trúc metadata đầu vào khớp `hash_contract.md Draft v0.2`. |

---

## 2. Kiến trúc Mô hình & Quy ước Phiên bản (`PENDING_MENTOR — D-02`)

### 2.1. Danh mục kiến trúc ứng viên theo lộ trình Giai đoạn 2
Hệ thống mô hình IDS kế thừa chuẩn PyTorch `torch.nn.Module`, tách biệt `model_id` (định danh kiến trúc) và `input_mode` để cho phép nâng cấp từ baseline lên mô hình chuỗi mà không phá vỡ giao diện FL/Đánh giá:

| `model_id` đề xuất | Giai đoạn dự kiến (`A1-W3-02`) | `input_mode` hỗ trợ | Trạng thái phê duyệt |
|---|---|---|---|
| `mlp_baseline` (`CFG-0`) | Tuần 4–5 (Baseline khởi đầu) | `"frame_2d"` `(B, F)` | **`PENDING_MENTOR` (`D-02`)** *(ứng viên baseline từ `A1/A2`)* |
| `cnn_1d` | Tuần 6 (Khảo sát chuỗi/frame) | `"frame_2d"` `(B, 1, F)` hoặc `"sequence_3d"` `(B, L, F)` | **`PENDING_MENTOR` (`D-02`)** *(ứng viên từ `A2/A1-W3-02`)* |
| `hybrid_cnn_bilstm` / `lstm` | Tuần 6 (Nếu chuỗi thời gian ổn định) | `"sequence_3d"` `(B, L, F)` | **`PENDING_MENTOR` (`D-02`)** *(ứng viên từ `A1-01 V1.3`)* |

### 2.2. Hợp đồng giao diện lớp `nn.Module` & Phiên bản
Mọi mô hình IDS triển khai trong `models/` bắt buộc tuân thủ chữ ký tối thiểu:

```python
class SGODIDSModel(torch.nn.Module):
    model_id: str          # vd: "mlp_baseline" | "cnn_1d" | "hybrid_cnn_bilstm"
    model_version: str     # SemVer, vd: "1.0.0"
    input_mode: str        # "frame_2d" | "sequence_3d"
    n_features: int        # F theo FeatureSpec được chọn (18, 22, 23, hoặc 10 mock)
    num_classes: int       # C (5 cho HCRL multiclass, 2 cho binary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Nhận x float32 shape (B, F) hoặc (B, L, F); trả về logits float32 shape (B, C)."""
```

- **Quy tắc đầu ra `forward()`:** Luôn trả về **raw `logits`** (`shape = (B, C)`, `dtype = torch.float32`), **không** nhúng `Softmax`/`Sigmoid` vào đầu ra cuối của `forward()` để tương thích chuẩn `CrossEntropyLoss`. *(Lưu ý: `A2 validate_model_output_contract()` trong `tensor_validation.py` L135–160 còn chấp nhận thêm `(B,)` và `(B, 1)` cho `BCEWithLogitsLoss` ở chế độ nhị phân và `float64`; tuy nhiên hợp đồng chuẩn GĐ2 thống nhất chuẩn `(B, C)` `float32` cho mọi mô hình để dùng chung `CrossEntropyLoss`, `softmax` và quy đổi `P(Attack)`.)*
- **Quy đổi xác suất khi suy luận / đánh giá:**
  - Đa lớp (`C = 5`): `probs = torch.softmax(logits, dim=-1)`, nhãn dự đoán `y_pred = torch.argmax(probs, dim=-1)`.
  - Quy đổi đa lớp → nhị phân (`A3 V1.1` / `DEC-003`): `P(Attack) = 1.0 - probs[:, 0]` (với chỉ số `0` luôn là lớp `"normal"`).
- **Quy ước đánh số phiên bản `model_version` (`MAJOR.MINOR.PATCH`):**
  - Tăng `MAJOR`: Thay đổi kiến trúc tầng, `n_features`, `feature_order`, `num_classes`, `class_order` hoặc `input_mode` (phá vỡ tương thích `state_dict`).
  - Tăng `MINOR`: Thêm metadata tương thích ngược hoặc tinh chỉnh hyperparameter không đổi shape `state_dict`.
  - Tăng `PATCH`: Sửa lỗi huấn luyện/inference không đổi cấu trúc tham số.

---

## 3. Hợp đồng Tensor Input / Output, Shape & Data Type

### 3.1. Bảng quy chuẩn Tensor giữa DataLoader (`C1/C2/A2`), Model và Evaluator (`A3`)

| Tensor | Chế độ | Shape bắt buộc | `dtype` bắt buộc | Miền giá trị & Ràng buộc | Nguồn tham chiếu |
|---|---|---|---|---|---|
| **Input `X` (Frame)** | `frame_2d` | `(B, F)` *(suy luận đơn có thể `(1, F)` hoặc `(F,)` trong adapter `A2`)* | `torch.float32` / `np.float32` | `B >= 1`, `F = spec.n_features`, `100%` hữu hạn (`0 NaN`, `0 ±Inf`), chuẩn hóa fit **chỉ trên `Train`** | `A2 tensor_validation.py`, `C2 W3Dataset(sequence_length=None)` |
| **Input `X` (Chuỗi)** | `sequence_3d` | `(B, L, F)` | `torch.float32` / `np.float32` | `B >= 1`, `L >= 1` (`sequence_length`), `F = spec.n_features`, `100%` hữu hạn; cửa sổ nhân quả không vượt `source_file`, thiếu `source_line`, `segment_id`, ranh giới split, hay `gap > 1.0s` | `A2 build_causal_3d_sequences()`, `C2 W3Dataset(sequence_length=L)` |
| **Target `y`** | Cả hai | `(B,)` | `torch.int64` / `np.int64` | `0 <= y < C` (`int`); ở chế độ `sequence_3d`, `y[i]` là nhãn của **frame cuối cùng** `t` trong cửa sổ `[t-L+1 .. t]` | `C2 W3Dataset`, `A2 validate_label_tensor()` |
| **Output `logits`** | Cả hai | `(B, C)` | `torch.float32` / `np.float32` | `100%` hữu hạn (`0 NaN`, `0 ±Inf`); `C = num_classes >= 2` | `A2 validate_model_output_contract()` |
| **Output `probs`** *(tùy chọn sau `softmax`)* | Suy luận / Eval | `(B, C)` | `torch.float32` | `0.0 <= p <= 1.0`, `sum(p, dim=-1) ≈ 1.0` (`tol = 1e-5`) | `A3 evaluation_metrics.py` |

### 3.2. Xử lý Tensor đặc biệt & Hạng mục `PENDING_C2_B3`
- **Chuyển đổi 3D cho `1D-CNN`:** `C2 W3Dataset` trả tensor dạng `(B, L, F)` (batch, time steps, features). Các mô hình PyTorch `nn.Conv1d` cần `(B, C_in, L)` phải thực hiện `x.transpose(1, 2)` **bên trong `forward()` của mô hình**, không yêu cầu DataLoader tự đổi trục so với hợp đồng `(B, L, F)` của `A2/C2`.
- **Chuẩn hóa đặc trưng (`Scaling`) cho FL Non-IID (`PENDING_MENTOR — DEC-007` / `PENDING_C2_B3`):**
  - Hiện tại `C1 src/w3_c1.py` chỉ fit `StandardScaler` trên cột `iat` (tách riêng ra `timing.csv`, không nằm trong `X.npy` 18 chiều của `hcrl_frame_18`), còn giá trị byte `data_0..7` (`0..255`), `dlc` (`0..8`), `can_id_int` (`0..2047` hoặc `29-bit`) giữ nguyên thang gốc ở `X.npy`.
  - Khi huấn luyện `MLP` / `1D-CNN` trên `23f/22f` hoặc `18f`, chiến lược chuẩn hóa toàn cục (*Fixed Protocol Scaling* như `/255.0` vs *Train-only StandardScaler* vs *Federated Mean/Var*) đang **`PENDING_MENTOR` (`DEC-007`)** và bắt buộc phải lưu tham số scaler vào `metadata` nếu dùng.

---

## 4. Feature Dimensions & Feature Order (`PENDING_MENTOR — DEC-007`)

> [!NOTE]
> `model_interface.md` không tự chọn trước profile nào làm chuẩn duy nhất. Giao diện tham số hóa theo `feature_profile` và khóa thứ tự cột từ `src/a2_input_spec/feature_config.py` (`Schema 1.0.0`, khớp `100%` với `A3` ở `hcrl_frame_18` và `mock_10`; lưu ý `A3 P1-W3-A3/configs/w03_a3/experiment_config.json` hiện lệch cột `payload_changed_bytes` thay cho `global_iat` ở `b2_baseline_a_23`/`b2_baseline_b_22` so với `A2`/`B2` — đã gắn cảnh báo đồng bộ trước `DEC-007`).

| `feature_profile` | `F` (`n_features`) | Thứ tự cột chính xác (`feature_order`) | Nguồn & Trạng thái hiện tại |
|---|---:|---|---|
| **`hcrl_frame_18`** | **18** | `('can_id_int', 'dlc', 'data_0', 'data_1', 'data_2', 'data_3', 'data_4', 'data_5', 'data_6', 'data_7', 'payload_mask_0', 'payload_mask_1', 'payload_mask_2', 'payload_mask_3', 'payload_mask_4', 'payload_mask_5', 'payload_mask_6', 'payload_mask_7')` | `PROPOSED` (`Schema 1.0.0`); **profile duy nhất** hiện được `C1 src/w3_c1.py` & `C2 W3Dataset` xuất/đọc trực tiếp; **`PENDING_MENTOR` (`DEC-007`)** nếu nâng lên `23f`/`22f`. |
| **`b2_baseline_a_23`** | **23** | 18 cột của `hcrl_frame_18` + `('inter_arrival_time', 'global_iat', 'can_id_freq_1s', 'rolling_mean_iat', 'rolling_std_iat')` | **`PENDING_MENTOR` (`DEC-007`)** & **`PENDING_C2_B3`** *(C1/C2 W3 chưa xuất `23f`; mới có trong `A2`, `B2`, `C2 W2`)*. |
| **`b2_baseline_b_22`** | **22** | `('dlc', 'data_0'..'data_7', 'payload_mask_0'..'payload_mask_7', 'inter_arrival_time', 'global_iat', 'can_id_freq_1s', 'rolling_mean_iat', 'rolling_std_iat')` *(loại bỏ `can_id_int`)* | **`PENDING_MENTOR` (`DEC-007`)** & **`PENDING_C2_B3`** *(cặp đối chứng bắt buộc chống học đường tắt `B1 K3`)*. |
| **`mock_10`** | **10** | `('can_id', 'dlc', 'data_0', 'data_1', 'data_2', 'data_3', 'data_4', 'data_5', 'data_6', 'data_7')` | `0.1.0-mock` *(chỉ dùng cho unit test & sanity regression)*. |

- **Danh sách `12` cột cấm rò rỉ (`EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS`, `src/a2_input_spec/feature_config.py` L52–65):**
  `timestamp`, `flag_raw`, `label`, `attack_type`, `source_file`, `source_line`, `label_provenance`, `segment_id`, `record_id`, `source_node`, `extra_field`, `split` (cùng cột alias `mapped_label` của C1/C2 và `is_shared_tail` trong `A3 experiment_config.json`) **tuyệt đối không được phép xuất hiện trong tensor đặc trưng `X`**.
- **Quy tắc byte theo `DLC` (`INP-06`, `IR-06`):** Với chỉ số byte `i < dlc`, giá trị byte phải hợp lệ (`0..255`, `payload_mask_i = 1.0`) — mặc định từ chối byte thiếu trong `DLC` (`within_dlc_missing_policy = "reject"` ở A2/C1/B2-code, chờ B2 đồng bộ văn bản `feature_extraction_spec_v1.md`). Với `i >= dlc`, đệm `data_i = 0.0` và `payload_mask_i = 0.0`.

---

## 5. Label Mapping: Binary vs Multiclass (`PENDING_MENTOR — DEC-003`)

Đồng bộ chặt giữa `A2 label_mapping.py`, `A3 config_loader.py` (`experiment_config.json`), `C1 src/w3_c1.py` và `C2 src/w3_loader.py`:

| Chế độ (`task_mode`) | `num_classes` (`C`) | `class_order` & Chỉ số ánh xạ bắt buộc (`int64`) | Cột nguồn HCRL (`G1`) | Trạng thái |
|---|---|---|---|---|
| **`multiclass`** *(khuyến nghị chính)* | **5** | `0: "normal"`, `1: "dos"`, `2: "fuzzy"`, `3: "gear"`, `4: "rpm"` | `attack_type` *(chữ thường; TXT suy ra `"normal"`)* | **`PENDING_MENTOR` (`DEC-003`)** |
| **`binary`** *(đối chứng)* | **2** | `0: "normal"` (`"Normal"` / `flag="R"` / TXT), `1: "attack"` (`"Attack"` / `flag="T"`) | `label` hoặc quy đổi từ `attack_type != "normal"` | **`PENDING_MENTOR` (`DEC-003`)** |

> [!WARNING]
> **Lưu ý kiểm định `C2 W3Dataset` vs `A2`:** Trong `C2 src/w3_loader.py` (`PR #19`), `label_mapping` chế độ `binary` kiểm tra key viết hoa `{"Normal": 0, "Attack": 1}` (khớp `w3_c1.py`), trong khi `multiclass` kiểm tra chữ thường `{"normal": 0, ..., "rpm": 4}`. Khi tạo/kiểm tra `.meta.json` và DataLoader, `class_order` luôn chuẩn hóa danh sách tên lớp viết thường `["normal", "dos", "fuzzy", "gear", "rpm"]` (hoặc `["normal", "attack"]`) và chấp nhận alias `"Normal"/"Attack"` từ bảng `report.json` của `C1/C2`.
>
> **Nghiệp vụ `label_provenance` (`PENDING_MENTOR — DEC-005`):** Tập `normal_run_data.txt` (`988.871` dòng hợp lệ) có nhãn suy diễn từ tên tệp (`inferred_from_source` / `inferred`). Các mô hình IDS và bộ đánh giá `A3` bắt buộc lưu truy vết nguồn nhãn để tách chỉ số đánh giá giữa tập quan sát cờ thật (`observed_flag`) và suy diễn.

---

## 6. `state_dict` và Cấu trúc Tham số cho FL & Hashing

Vì `D-02` chưa chốt kiến trúc cụ thể, `model_interface.md` quy định **chuẩn bất biến cho mọi `state_dict`** nhằm bảo đảm `B3 Flower Client`, `C2 FedAvg Server` và `C3 sgod-torch-bin-v1` vận hành thống nhất cho cả `MLP`, `1D-CNN` và `Hybrid CNN-BiLSTM`:

1. **Chuẩn hóa Tensor trong `state_dict` trước khi trao đổi / lưu / băm:**
   - Phải là `collections.OrderedDict[str, torch.Tensor]` sắp xếp theo thứ tự tự điển khóa (`sorted(state_dict.keys())`) hoặc thứ tự đăng ký cố định của kiến trúc đã khóa.
   - Mọi tensor tham số bắt buộc chuyển về **`device="cpu"`**, **`contiguous()`**, **`dtype = torch.float32`** (cấm `float16`/`bfloat16`/`float64` hoặc sparse tensor khi trao đổi qua FL/Blockchain — giảm rủi ro `R2-05`).
   - Mọi phần tử tham số phải **hữu hạn `100%`** (`torch.isfinite(tensor).all() == True`).
2. **Quy ước phân nhóm tầng (tổng quát cho mọi kiến trúc):**
   - Khối trích xuất đặc trưng: tiền tố `backbone.*` hoặc `encoder.*` (chứa trọng số `*.weight`, `*.bias`).
   - Khối phân loại đầu ra: tiền tố `classifier.*` (tầng tuyến tính cuối có `out_features = num_classes`).
3. **Quy tắc đối với Buffers (ví dụ `BatchNorm` `running_mean` / `running_var` / `num_batches_tracked`):**
   - Trong môi trường FL Non-IID (`Dirichlet α = 0.5`), việc trộn `BatchNorm` buffers hoặc `num_batches_tracked` (`int64`) trong `FedAvg` dễ gây lệch thống kê và lỗi kiểu khi chia trọng số.
   - Do đó mặc định khuyến nghị: các kiến trúc ưu tiên dùng `LayerNorm` / không dùng `BatchNorm` hoặc **khóa danh sách `trainable_parameter_keys` (chỉ gồm `named_parameters()`, loại trừ non-trainable buffers)** khi truyền qua `FedAvg` — **xác nhận chi tiết giữa `A2`, `B3`, `C2` gắn trạng thái `PENDING_C2_B3`**.
4. **Chuẩn tuần tự hóa nhị phân `sgod-torch-bin-v1` (liên kết `C3 hash_contract.md Draft v0.2`):**
   - Việc băm `SHA-256` **không được băm trực tiếp file pickle `.pt`** (vì zip header/timestamp pickle có thể đổi giữa các lần lưu dù trọng số giống hệt nhau).
   - Mã băm `weights_sha256` phải tính trên luồng byte chuẩn hóa tuần tự theo thứ tự khóa `state_dict` (header chuẩn `sgod-torch-bin-v1` + tên khóa UTF-8 + `ndim/shape/dtype` + raw bytes little-endian C-contiguous). Giao thức byte chi tiết sẽ được `C3` khóa và kiểm thử round-trip bit-level ở `P2-W4-C3` (hạn `13/12`, trạng thái **`PENDING_C3_A2_A1`**).

---

## 7. Quy chuẩn Lưu, Tải và Kiểm tra Checkpoint `.pt`

### 7.1. Quy ước cặp tệp Checkpoint (`checkpoints/`)
Mỗi checkpoint mô hình được lưu bắt buộc dưới dạng **cặp 2 tệp cùng tiền tố** (không nhúng Python object tùy biến vào `.pt`):
1. `<run_id>_round<R>_best.pt` — Chỉ lưu `state_dict` thuần (`OrderedDict` tensor `float32` trên CPU).
2. `<run_id>_round<R>_best.meta.json` — Tệp sidecar JSON UTF-8 (LF) chứa toàn bộ siêu dữ liệu xác minh.

### 7.2. Schema bắt buộc của `<checkpoint>.meta.json`

```json
{
  "contract_version": "1.0.0",
  "model_id": "mlp_baseline",
  "model_version": "1.0.0",
  "model_signature": "<64-char-hex-sha256>",
  "input_mode": "frame_2d",
  "sequence_length": null,
  "schema_version": "1.0.0",
  "feature_profile": "hcrl_frame_18",
  "n_features": 18,
  "feature_order": ["can_id_int", "dlc", "..."],
  "scaler_policy": "PENDING_MENTOR",
  "task_mode": "multiclass",
  "num_classes": 5,
  "class_order": ["normal", "dos", "fuzzy", "gear", "rpm"],
  "training_origin": "MOCK",
  "round_id": 0,
  "epoch": 1,
  "seed": 42,
  "split_manifest_sha256": "<64-char-hex-sha256>",
  "state_dict_keys": ["..."],
  "state_dict_shapes": {"...": [64, 18]},
  "state_dict_sha256": "<64-char-hex-sha256>",
  "val_metrics": {
    "macro_f1": 0.0,
    "val_loss": 0.0,
    "benign_fpr": 0.0
  },
  "checkpoint_frozen": true,
  "created_at_utc": "2026-12-05T12:00:00+00:00"
}
```

### 7.3. Quy trình Load & Verify Checkpoint (`verify_checkpoint()`)
Mọi bên tiêu thụ checkpoint (`A2` inference, `A3` evaluation, `B3` khởi tạo FL Client, `C2` FL Server khởi tạo Global Model, `C3` hash audit) bắt buộc thực thi đủ 6 bước sau theo đúng thứ tự:
1. **Existence Check:** Kiểm tra tồn tại đồng thời cả `<name>.pt` và `<name>.meta.json`; thiếu một trong hai → từ chối (`CHECKPOINT_INCOMPLETE`).
2. **Metadata Validation:** Đọc JSON, xác nhận khớp `schema_version`, `feature_profile`, `n_features`, `feature_order`, `num_classes`, `class_order`, `model_id`, `model_version` và `model_signature` với cấu hình chạy hiện tại.
3. **Origin & Freeze Gate (`A3 V1.1`):** Nếu đánh giá tập `test`, bắt buộc `checkpoint_frozen == true`; ở các vòng thử nghiệm Tuần 4 trước khi khóa HCRL thật, chỉ cho phép `training_origin ∈ {"MOCK", "SYNTHETIC"}` khi chạy smoke test (`REAL` chỉ mở sau khi Mentor chốt `D-01` & `C1→C2` bàn giao bản khóa).
4. **Safe Load (`weights_only=True`):** Nạp `.pt` bằng **`torch.load(pt_path, map_location="cpu", weights_only=True)`** (cấm tuyệt đối dùng `weights_only=False` để tránh thực thi mã pickle độc hại).
5. **Parameter Structural & Finiteness Check:** Kiểm tra tập khóa `list(state_dict.keys()) == meta["state_dict_keys"]`, từng tensor có `shape == meta["state_dict_shapes"][k]`, `dtype == torch.float32`, và `torch.isfinite(tensor).all() == True`.
6. **Integrity Check:** Tính `SHA-256` chuẩn hóa trên `state_dict` vừa nạp (theo chuẩn `sgod-torch-bin-v1`) và đối chiếu khớp `100%` với `meta["state_dict_sha256"]`; sai khác dù 1 bit → từ chối (`CHECKPOINT_HASH_MISMATCH`).

---

## 8. Quy tắc Tương thích giữa các Client (`Model Signature & Version Compatibility`)

Trong mạng Học liên kết có `K` client (`K = 3..5`, hiện `B1 W04` giả định `K = 5` gắn `PENDING_A1_C4`), tất cả Client và Server thuộc cùng một phiên huấn luyện (`task_id`) **bắt buộc** đồng bộ theo `model_signature`:

```python
model_signature = sha256_canonical_json({
    "model_id": model_id,
    "model_version": model_version,
    "input_mode": input_mode,
    "sequence_length": sequence_length,
    "schema_version": schema_version,
    "feature_profile": feature_profile,
    "feature_order": list(feature_order),
    "task_mode": task_mode,
    "num_classes": num_classes,
    "class_order": list(class_order),
    "param_shapes": {k: list(v.shape) for k, v in state_dict.items()},
})
```

### Bảng kiểm tra tương thích bắt buộc giữa các Client
1. **Không lai ghép phiên bản hoặc kiến trúc (`D-02`):** Client dùng `mlp_baseline` (`v1.0.0`) không thể tham gia vòng FL của `cnn_1d` (`v1.0.0`). Sai `model_id` / `model_version` / `model_signature` → từ chối ngay trước huấn luyện (`VERSION_MISMATCH` / `SIGNATURE_MISMATCH`).
2. **Không lai ghép chiều đặc trưng (`DEC-007`):** Toàn bộ `K` client trong 1 phiên phải dùng chung một `feature_profile` (`18f`, `22f`, hoặc `23f`) và chung `feature_order`.
3. **Không lệch bảng ánh xạ nhãn (`DEC-003`):** Dù dữ liệu cục bộ của một Client Non-IID có thể thiếu một vài lớp tấn công (vd Client chỉ có lớp `{0, 1}`), lớp classifier đầu ra **vẫn phải giữ nguyên kích thước `C = 5`** theo `class_order` toàn cục `["normal", "dos", "fuzzy", "gear", "rpm"]`, tuyệt đối không co giãn `num_classes` theo `max(y_local) + 1`.
4. **Quy tắc đổi kiến trúc ở Tuần 6 (`R2-02`):** Khi chuyển từ `MLP` (Tuần 4–5) sang `1D-CNN/LSTM` (Tuần 6), bắt buộc cấp `task_id` mới hoặc tăng `model_version` (`MAJOR`) và tạo `model_signature` mới; cấm ghi đè checkpoint cũ của `MLP`.
