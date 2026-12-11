# SGOD A2 — Đặc tả Tích hợp Schema `1.0.0`, Đối chiếu B1/B2 & Kiểm soát Data Leakage

- **Phiên bản:** `1.0.0` (`PROPOSED / PENDING_APPROVAL` cho cấu hình B1/B2 thật; vẫn giữ song song `0.1.0-mock` cho kiểm thử tương thích ngược)
- **Phạm vi:** Giao diện đầu vào IDS (A2) tích hợp hợp đồng dữ liệu của B1 (`SGOD-P1-W02-B1`) và B2 (`SGOD-Group6-IDS-feature-P1-W2-B2-data-preprocessing`)
- **Lưu ý trung thực:** Các file raw HCRL (`17.558.346` bản ghi) **không có trong workspace**; phần tích hợp đã kiểm thử trực tiếp trên **5 file fixture đã chuẩn hóa của B1 (`12` dòng)** và **dữ liệu giả lập theo chuẩn B1/B2**, chưa chạy trên full 17.55 triệu dòng.

---

## 1. Bảng Đối chiếu Kỹ thuật B1 vs B2 vs A2

| Tiêu chí | B1 (`SGOD-P1-W02-B1`) | B2 (`SGOD-P1-W02-B2`) | A2 `1.0.0` (Giải pháp tích hợp trong repo A2) |
|---|---|---|---|
| **Schema Version** | Kế thừa W01-B2 + 2 cột đề xuất (`D6` chưa chốt) | `W01-B2` + đề xuất schema v2 (`PENDING APPROVAL`) | `1.0.0` (`PROPOSED`), giữ song song `0.1.0-mock` |
| **Số cột chuẩn hóa** | Tài liệu ghi "15+2=17", thực tế `COLUMNS` trong `preprocess.py` có **18 cột** (`16` gốc + `2` mới) | `SCHEMA_COLS_W01_B2` có **16 tên cột** (`can_parser.py` xuất `17` cột gồm `label_provenance`) | `RAW_NORMALIZED_SCHEMA_V1_0_0` hỗ trợ **16–18 cột** (`NORMALIZED_BASE_COLUMNS_16` & `NORMALIZED_COLUMNS_18`) |
| **`can_id`** | Chuỗi hex lowercase (`"0130"`, `"043f"`) | Hex string -> `can_id_int` (`Baseline-A`) hoặc bỏ (`Baseline-B`) | `adapter.parse_can_id_value()` nhận cả hex string và int |
| **`dlc`** | Integer `[0, 8]` (HCRL: `{2, 5, 6, 8}`) | Integer `int8` `[0, 8]` | Integer `[0, 8]`, reject số thực/ngoài miền |
| **`data_0..data_7`** | Chuỗi hex 2 ký tự (`"fe"`, `"01"`) hoặc `""` khi `i >= dlc` | **Lệch kiểu trong code B2:** `can_parser.py` xuất hex string, nhưng `feature_extraction.py` gọi `pd.to_numeric()` gây `NaN` với `"fe"` và sai hệ 10 với `"10"` | `adapter.parse_payload_byte_value()` **sửa trong A2**: parse chuẩn cả hex string (`"fe"→254`, `"10"→16`) lẫn int |
| **Padding `i >= dlc` & Missing `i < dlc`** | `""` trong CSV (`null`), không coi là lỗi | Byte `0.0` + `payload_mask_i = 0` (`1` nếu `i < dlc`) | `0.0` + `payload_mask_i = 0` ngoài DLC; **cập nhật `v1.2`:** byte thiếu bên trong `i < dlc` mặc định `reject` (hoặc `mark_missing` giữ `NaN` + `mask=0` + `missing_within_dlc_mask`), không điền `0x00`; cấu hình tường minh `payload_encoding="hex"\|"decimal"\|"auto"` cho C1/C2 |
| **`timestamp` & Temporal** | String decimal (giữ chính xác), không tự cắt gap | `float64`; 5 feature nhân quả reset theo `(source_file, split, segment_id, gap > 1s)` | Loại `timestamp` khỏi `X`; hỗ trợ cả frame-only (`18` chiều) và temporal (`22`/`23` chiều, `PENDING DEC-007/009`) |
| **`label` & `attack_type`** | `label`: `{0,1}`; `attack_type`: `normal/dos/fuzzy/gear/rpm` | Giống B1; loại khỏi `X` | `LabelMapper.for_hcrl()`: tách bạch `binary` vs `multiclass`, không tự gộp/chuyển đổi, báo lỗi nhãn lạ |
| **`label_provenance`** | `"observed_flag"` / `"inferred_from_source"` | `"observed"` / `"inferred"` | Chuẩn hóa provenance khi audit metadata (`observed`/`inferred`), **cấm vào `X`** (`PENDING D6/DEC-005`) |
| **`segment_id`** | Integer `>= 0` (tăng sau mỗi gap `> 1.0s`) | Giữ làm boundary marker (`PENDING DEC-005`) | Chỉ dùng để reset lịch sử temporal, **cấm vào `X`** |
| **Duplicate / Shared-Tail** | Đo được **891.068 dòng** shared-tail ở 4 CSV (`D3` chưa chốt) | `shared_tail_policy="exclude"` (`DEC-002` pending); phân biệt content hash CAN vs observation overlap | Hỗ trợ cấu hình `"exclude"` / `"isolate"` / `"keep"`; không xóa mù quáng bản ghi ECU trùng |
| **Split & Scaler** | Chưa chia train/val/test trong B1 | Purged Temporal `70/15/15`, purge gap `1%`, scaler fit Train | `purged_temporal_split` + `SimpleImputer(median)` + `Scaler` fit **chỉ trên `X_train`** |
| **FL Client Partition** | Chưa chốt (`D5` blocker) | Đề xuất tạm `1 CSV = 1 client` (`DEC-004` pending) | Giữ cấu hình mở, xuất metadata đồng nhất cho FL (`feature_order`, `num_classes`, `schema_version`) |

---

## 2. Kiến trúc Pipeline Tích hợp A2 `1.0.0`

Luồng thực thi trong `src/a2_input_spec/preprocessing.py` (`run_integrated_v1_pipeline` & `stream_transform_normalized_csv`):

```text
Normalized B1/B2 Input (DataFrame hoặc CSV stream theo chunk)
  → [1] validate_normalized_input_dataframe()   # Schema 1.0.0, DLC, timestamp, chặn label khi inference
  → [2] purged_temporal_split()                 # Chia theo thời gian + purge gap + shared_tail_policy (PENDING DEC-002)
  → [3] adapt_normalized_to_features()          # Giải mã Hex/Int + DLC mask + Temporal reset theo ranh giới
  → [4] Feature Mapping & assert_no_label_or_leakage_in_features()
  → [5] LabelMapper.for_hcrl()                  # Tách X và y, không bỏ mẫu âm thầm
  → [6] Train-only SimpleImputer(median) + StandardScaler/MinMaxScaler
  → [7] validate_tensor_pair()                  # Kiểm định X (float32) & y (int64)
  → [8] audit_pipeline_leakage()                # Audit 7 lớp rò rỉ dữ liệu & cảnh báo CAN ID shortcut
  → [9] IntegratedPipelineResult (.to_summary_dict() + .pipeline.save())
```

---

## 3. Các cấu hình Profile của Schema `1.0.0`

| Profile | `schema_version` | Số chiều | Danh sách / Đặc điểm | Trạng thái |
|---|---|---|---|---|
| `mock_10` | `0.1.0-mock` | `10` | `can_id, dlc, data_0..data_7` | `MOCK` (tương thích ngược) |
| `hcrl_frame_18` | `1.0.0` | `18` | `can_id_int, dlc, data_0..7, payload_mask_0..7` | `PROPOSED` (không dùng tham số temporal chưa duyệt) |
| `b2_baseline_a_23` | `1.0.0` | `23` | `18` frame + `5` causal temporal features | `PENDING_APPROVAL` (`DEC-007`, `DEC-009`) |
| `b2_baseline_b_22` | `1.0.0` | `22` | `17` frame (bỏ `can_id_int`) + `5` temporal features | `PENDING_APPROVAL` (`DEC-007` ablation) |

---

## 4. Hợp đồng Tensor (2D / 3D / Target Output) & CAN ID / Payload (`v1.1`)

1. **Tensor 2D mặc định (`PROPOSED`):** `X` có shape `(B, d)`, `dtype = numpy.float32`, trong đó `d` gắn động với `spec.n_features` (`10`, `18`, `22` hoặc `23`, không hardcode `d=10`). `y` có shape `(B,)`, `dtype = numpy.int64`, giá trị nguyên trong `[0, C-1]`.
2. **Tensor 3D tùy chọn (`OPEN`):** Shape `(B_seq, L, d)`, kiểm định qua `validate_tensor_pair(..., allow_sequence_3d=True, expected_seq_len=L)`. Hàm `build_causal_3d_sequences()` chỉ tạo cửa sổ nhân quả khi nằm hoàn toàn trong cùng `(source_file, split, segment_id)` và khoảng thời gian liên tiếp `<= gap_seconds` (`1.0s`), không ép buộc kiến trúc sequence khi nhóm chưa chốt model.
3. **Target & Model Output Contract (`validate_model_output_contract`):**
   - **Binary:** Chấp nhận `(B,)` hoặc `(B, 1)` cho `BCEWithLogitsLoss`, hoặc `(B, 2)` cho `CrossEntropyLoss`; `y ∈ {0, 1}` (`int64`).
   - **Multiclass:** Bắt buộc logits shape `(B, C)` với `C == label_mapper.num_classes >= 2`; không có nhãn ngoài miền, không âm thầm bỏ mẫu.
4. **CAN ID & Payload Contract (`v1.2` cho B2 / C1 / C2):**
   - **CAN ID 11-bit vs 29-bit:** Hỗ trợ cả Standard 11-bit (`[0, 2047]`) và Extended 29-bit (`[0, 536870911]`) qua `allow_extended` và `base="auto"|"hex"|"dec"`, bảo toàn leading-zero hex (`"0000"`, `"0130"`). Tuyệt đối **không dùng `/2047` làm mẫu số chung cho 29-bit** (`> 1.0`). Hàm `encode_can_id_fixed_domain()` cung cấp 3 chế độ `PROPOSED`: `"type_separated"` (11-bit chia `2047.0` kèm `is_extended=0.0`, 29-bit chia `536870911.0` kèm `is_extended=1.0`), `"domain_29bit"` (chia chung `536870911.0`), hoặc `"domain_11bit_strict"`; ngoài ra có `encode_can_id_bit_vector()` (`11` hoặc `29` bit `float32`). Mọi CAN ID transform đồng nhất giữa Training và Inference.
   - **Payload Encoding cho C1/C2 (`payload_encoding`):** Luồng B1/B2/C1/C2 cần truyền tường minh `payload_encoding="hex"` (chuỗi `"00".."ff"`, `"0x.."`), `payload_encoding="decimal"` (`"0".."255"`), hoặc dùng `"auto"` kèm `strict_encoding=True` để từ chối batch 2 chữ số gây nhập nhằng thay vì suy đoán mù.
   - **Byte `0x00` thật vs Padding vs Missing trong DLC (`within_dlc_missing_policy`):** Byte `0x00` thật tại `i < dlc` có `data_i=0.0, payload_mask_i=1`; padding tại `i >= dlc` có `data_i=0.0, payload_mask_i=0` (reject byte khác `0` khi `strict_padding=True`). Với byte bị thiếu ở `i < dlc`, `v1.2` mặc định `within_dlc_missing_policy="reject"` (ném `AdapterParseError`), hoặc `"mark_missing"` giữ `data_i=NaN`, `payload_mask_i=0`, và ghi vào `AdaptedBatch.missing_within_dlc_mask` — **không tự điền `0x00`**.

5. **Hợp đồng Purge Gap 1% & Shared-Tail Policy (`src/a2_input_spec/preprocessing.py` — `PENDING DEC-002 / DEC-008`):**
   - **Purge Gap 1%:** Trong `purged_temporal_split()`, `gap = span * 0.01` được tính theo **1% khoảng thời gian hoạt động (`max_ts - min_ts`) của từng `source_file` trace**, chèn hai dải `"purged"` tại `[tv_cut - gap/2, tv_cut + gap/2]` (giữa Train/Val) và `[vt_cut - gap/2, vt_cut + gap/2]` (giữa Val/Test). Mọi cửa sổ thời gian/3D và lịch sử IAT đều reset tại ranh giới `split`/`source_file`/`segment_id`/`gap > 1.0s`, đồng thời `audit_pipeline_leakage()` kiểm tra Observation Identity Overlap.
   - **Shared-Tail `891.068` dòng vs CAN Periodic Duplicate:** Shared-tail là đoạn trùng chéo giữa 4 CSV (`[1478200727.419470, 1478201209.058944]`), khác với các khung ECU phát định kỳ hợp lệ trong một trace (vẫn giữ nguyên ở `Train`). Hai chính sách `"exclude"` (gán `"excluded_shared_tail"`, loại khỏi đánh giá) và `"isolate"` (gán `"shared_tail_eval"`, giữ riêng để kiểm chứng ngoài) đều có thể cấu hình qua `shared_tail_policy` và **vẫn đang `PENDING REVIEW`**.

---

## 5. So sánh Chiến lược Chuẩn hóa trong Federated Learning (`OPEN — CHƯA CHỐT`)

| Tiêu chí đánh giá | 1. Fixed-Domain Scaling (Biên giao thức cố định — `PROPOSED`) | 2. Global Statistics (Thống kê tập trung toàn cục) | 3. Federated Mean/Variance Aggregation |
|---|---|---|---|
| **Công thức / Cơ chế** | `data_i / 255.0`, `dlc / 8.0`; CAN ID theo loại (`is_extended=0 → id/2047.0`, `is_extended=1 → id/536870911.0`) hoặc `id/536870911.0` / bit-vector `29` bit (**không** dùng `/2047` chung cho 29-bit) | Fit `StandardScaler`/`MinMaxScaler` trên toàn bộ train tập trung (hoặc tập tham chiếu) | Mỗi client gửi $(\sum x_k, \sum x_k^2, n_k)$ vòng đầu để server tính $\mu_{\text{global}}, \sigma_{\text{global}}$ |
| **Ưu điểm** | Zero-communication overhead; đồng nhất 100% giữa mọi client & khi suy luận | Phân phối chuẩn hóa sắc nét cho đặc trưng không có biên cố định (`IAT`, `freq_1s`) | Giữ được sức mạnh Z-score trên biến không biên (`IAT`) mà không lộ dữ liệu thô |
| **Nhược điểm** | Không áp dụng trực tiếp được cho `inter_arrival_time` / `can_id_freq_1s` vì không có trần cứng | Yêu cầu truy cập tập trung hoặc tập train đại diện toàn hệ thống (dễ vi phạm FL thuần) | Cần thêm 1 vòng phối hợp khởi tạo và quy ước kiểm chứng trên Blockchain (C3) |
| **Tính Non-IID** | **Rất ổn định:** biến đổi bất biến với lệch phân phối giữa các client | Dễ lệch nếu tập dùng fit không đại diện các client khác | **Ổn định tốt:** thống kê toàn cục phản ánh đúng tổng thể non-IID các client tham gia |
| **Nguy cơ Data Leakage** | **Bằng 0** (stateless, không đọc thống kê val/test hay client khác) | An toàn nếu fit trên `X_train`; **nguy cơ leakage cao** nếu fit trước khi split | An toàn nếu các client chỉ đóng góp thống kê từ tập `train` cục bộ của mình |
| **Training/Inference Consistency** | Tuyệt đối nhất quán, không phụ thuộc trạng thái `fitted_scaler` | Nhất quán qua artifact `.joblib`/`.meta.json` của cùng một phiên bản | Nhất quán nếu server phát lại vector $(\mu_{\text{global}}, \sigma_{\text{global}})$ vào artifact chung |
| **Khả năng áp dụng khi client khác phân bố** | Phù hợp nhất cho feature khung CAN thuần (`hcrl_frame_18`) | Kém linh hoạt nếu client mới có tải bus khác xa tập train gốc | Phù hợp cho feature temporal không có biên trên (`b2_baseline_a_23` / `b2_baseline_b_22`) |

> **Trạng thái:** `OPEN` — Cần **A1 / Nhóm FL / Nhóm C** chốt phương án trước khi tích hợp vòng FL đầu tiên (đặc biệt nếu sử dụng đặc trưng thời gian `IAT` trong B2 Baseline-A/B).

---

## 6. Hướng dẫn chạy kiểm thử và tái lập (`60/60 PASSED`)

```bash
cd A2_IDS_INPUT_SPEC
python -m compileall -q src tests examples
python -m pytest -v -rs
python examples/demo_pipeline.py
python examples/run_integration_v1.py
```
