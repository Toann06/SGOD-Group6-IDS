# SGOD-P2-W4-A1 · BÁO CÁO ĐỒNG BỘ LIÊN NHÓM (`A1_CROSS_TEAM_ALIGNMENT.md`)

| Thuộc tính | Giá trị xác minh |
|---|---|
| **Mã nhiệm vụ** | `P2-W4-A1` *(Giai đoạn 2 — Tuần 4, rà soát đồng bộ liên nhóm `A ↔ B ↔ C` tại `05/12/2026`)* |
| **Phiên bản** | `v1.0.2` (`05/12/2026`) |
| **Nguồn đối chiếu trực tiếp** | `A2` (`75f8886`), `A3` (`PR #17`), `A1 W03` (`136ed26`), `B1 W03` (`PR #5`) & `B1 W04` (`PR #18`), `B2 W03` (`PR #12`), `B3 W03` (`PR #15`), `C1 W03` (`PR #14`), `C2 W03` (`PR #19`), `C3 W03` (`PR #13` & `PR #16`) |
| **Tài liệu hợp đồng đi kèm** | [model_interface.md](model_interface.md), [fl_contract.md](fl_contract.md) |

---

## 1. Đối chiếu với Đặc tả Input Tensor của A2 (`src/a2_input_spec/`, commit `75f8886`)

| Hạng mục đối chiếu | Đặc tả của A2 | Trạng thái khớp với `model_interface.md` & `fl_contract.md` | Ghi chú / Điểm còn mở |
|---|---|---|---|
| **Dual-Schema & Versioning** | `0.1.0-mock` (`mock_10`) + `Schema 1.0.0` (`PROPOSED`) | **ALIGNED** | Mọi `.pt.meta.json` kế thừa `schema_version`, `feature_profile`, `feature_order`. |
| **3 Profile HCRL (`F`)** | `hcrl_frame_18` (`18f`), `b2_baseline_a_23` (`23f`), `b2_baseline_b_22` (`22f`, bỏ `can_id_int`) | **ALIGNED** *(cấu trúc)* \| **`PENDING_MENTOR`** *(chọn profile chính)* | `model_interface.md` tham số hóa theo `F ∈ {18, 22, 23}`; chờ chốt `DEC-007`. |
| **Dtype & Shape Input/Output** | `X: float32 (B, F)` hoặc `(B, L, F)`; `y: int64 (B,)`; `logits: float32 (B, C)` hữu hạn | **ALIGNED** | Khớp `validate_feature_tensor()`, `validate_label_tensor()`, `validate_model_output_contract()`. |
| **Cửa sổ 3D nhân quả** | Không vượt `source_file`, `split`, `segment_id`, `gap > 1.0s` (`66/72` chuỗi sạch trên mẫu B1/B2) | **ALIGNED** | `L` chính thức cho `1D-CNN/LSTM` đang **`PENDING_MENTOR` / `PENDING_C2_B3` (`DEC-009`)**. |
| **Anti-Leakage & DLC** | Chặn `12` cột `EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS` (`feature_config.py`: gồm `label`, `extra_field`, v.v.) + `mapped_label`; mặc định `within_dlc_missing_policy = "reject"` | **ALIGNED** *(code A2/C1)* \| **`PENDING_B2`** *(văn bản `IR-06`)* | Cần B2 cập nhật `docs/preprocessing/feature_extraction_spec_v1.md` §6.2 (`NaN→0, mask=1`) cho khớp. |
| **Cổng `--c1-c2-output`** | Đã hỗ trợ file `.npz/.csv/.parquet` **và thư mục `X.npy + y.npy`** + cột `mapped_label` (`19/19`, `79/79`, `310` cross-repo) | **ALIGNED** \| **`PENDING_C2_B3`** *(chạy full HCRL)* | `2 SKIP` hiện tại ở A2 (`GROUP_C_PIPELINE_OUTPUT_VALIDATION`, `REAL_RAW_HCRL`) sẽ đóng ngay khi C1/C2 xuất bản chạy thật. |

---

## 2. Đối chiếu Giao diện với C1, C2 (`W3Dataset`) và B1, B2, B3

### 2.1. Đối chiếu trực tiếp C1 (`src/w3_c1.py`) & C2 (`src/w3_loader.py`, `PR #19`)

| Tiêu chí | Thực tế trong `C1 w3_c1.py` & `C2 W3Dataset` | So sánh với `A2` / `A1` / `A3` | Mức độ tương thích |
|---|---|---|---|
| **Cấu trúc thư mục xuất** | `{train,val,test}/{X.npy, y.npy, metadata.csv, timing.csv, report.json, batches/}` | Khớp trực tiếp với cờ `--c1-c2-output <thư mục>` mới trong `A2 sanity_check.py` | **ALIGNED** |
| **Hồ sơ đặc trưng hỗ trợ** | `C1 w3_c1.py` & `C2 W3Dataset` hiện **khóa cứng `hcrl_frame_18` (`18f`)**; `iat_scaled` xuất tách riêng trong `timing.csv` | Nếu Mentor (`DEC-007`) chọn `23f` (`b2_baseline_a_23`) hoặc `22f` (`b2_baseline_b_22`), `C1` và `C2 W3Dataset` **chưa đọc/xuất được `23f/22f`** | **`PENDING_MENTOR` (`DEC-007`) & `PENDING_C2_B3`** |
| **Tensor & Cửa sổ 3D (`C2`)** | `W3Dataset` trả `(F,)` / `(B, 18)` hoặc `(L, 18)` / `(B, L, 18)` `float32`, nhãn `y` `int64` frame cuối, chặn nhảy `source_file`, thiếu `source_line`, `dt > 1.0s` | Khớp `100%` với `A2 build_causal_3d_sequences()` và `model_interface.md` (`dt == 1.0s` giữ liên tục, `> 1.0s` cắt đoạn) | **ALIGNED** |
| **Label mapping JSON** | `C1`/`C2` dùng `{"Normal": 0, "Attack": 1}` cho `binary` và `{"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4}` cho `multiclass` | Khớp chỉ số `{0..4}` & `{0,1}` của `A2`/`A3`; lưu ý chữ hoa `"Normal"/"Attack"` trong `report.json` binary của C1/C2 | **ALIGNED** *(đã ghi chú alias trong `model_interface.md` §5)* |
| **`StandardScaler` IAT** | `C1` chỉ fit `StandardScaler` trên IAT hợp lệ của `Train` (`scaler.json`) cho `timing.csv`; `X.npy` 18f giữ nguyên thang gốc (`CAN ID`, `DLC`, `0..255`) | Chưa có chuẩn scaling cho các cột `data_0..7` / `can_id_int` / `23f` khi đưa vào mạng nơ-ron `MLP`/`CNN` dưới dữ liệu FL Non-IID | **`PENDING_MENTOR` (`DEC-007`) & `PENDING_C2_B3`** |

### 2.2. Đối chiếu với B1 (`W03 PR #5` & `W04 PR #18`), B2 (`W03 PR #12`) và B3 (`W03 PR #15`)

| Thành phần | Thực tế trong B1 / B2 / B3 | Phát hiện tương thích & Xung đột | Trạng thái |
|---|---|---|---|
| **Khóa định danh `(source_file, source_line)`** | **`B2 can_parser.py` & `B1 W04` (`src/partition/build_index.py`, `client_io.py`) đánh `source_line` bắt đầu từ `0` (`0-based`).** Ngược lại, **`C1` (`src/c1_cleaner.py`, `docs/W3-C1.md`) và `C2` (`src/w3_loader.py` kiểm `if line < 1`) đánh `source_line` bắt đầu từ `1` (`1-based`).** | **XUNG ĐỘT NGHIÊM TRỌNG KHI NỐI `B1 W04 partition_map.json` VÀO `C1/C2`.** Nếu B3 lấy khóa 0-based của B1 khớp trực tiếp sang `metadata.csv` 1-based của C1/C2 mà không cộng/trừ `1`, mọi dòng dữ liệu sẽ lệch 1 vị trí hoặc lỗi thiếu dòng đầu/cuối. | **`CONFLICT_DETECTED` (`PENDING_C2_B3` & `B1/C1`)** |
| **Phân vùng Client FL (`B1 W04 PR #18`)** | `B1 W04` chia `Train-only` (`seed=42`, giả định `K=5`, `8` kịch bản `iid`, `label Dirichlet α∈{1.0,0.5,0.1}`, `nsiid`, `time`), đạt `47/47` test; đồng thời phát hiện split thời gian làm `Fuzzy` lệch `73.6/11.5/13.3` và bỏ tail mất ~20% dòng | Khớp nguyên tắc `Train-only` & `0` rò rỉ `Val/Test` trong `fl_contract.md`; cần A1/C4 chốt `K` (`3..5`) và Mentor chốt `DEC-004`, `DEC-002` | **`PENDING_MENTOR` (`DEC-002`, `DEC-004`)** |
| **Đánh giá sẵn sàng `B3 W03` (`PR #15`)** | `B3` rà mẫu `C2 W02` (`18, 18`): `tensor_batch_contract_pass=true` nhưng `partition_ready=false`; nhánh `PR #15` tách trước các commit mới trên `main` (`git diff --diff-filter=D origin/main...pr15` xác nhận **`0` tệp bị xóa trên `main`**) | `PR #15` không xóa tệp `C3` khi merge, nhưng **nên rebase theo `main`** trước khi merge để chạy kiểm thử hồi quy đồng bộ | **`NEEDS_REBASE_PR15`** |
| **Rào cản của `B2` (`BLOCKERS.md`)** | `B2` tự gắn `NOT_READY_FOR_TRAINING`: `BLK-001` (`'observed'/'inferred'` của B2 vs `'observed_flag'/'inferred_from_source'` của B1/B3/C1) và `IR-06` văn bản | `A2`/`A3` đã chấp nhận cả 2 biến thể chuỗi tạm thời; cần chốt 1 chuẩn duy nhất (`DEC-005`) và B2 sửa `feature_extraction_spec_v1.md` | **`PENDING_MENTOR` (`DEC-005`) & `PENDING_B2`** |

---

## 3. Đối chiếu với A3 (`PR #17`), C3 (`PR #16`) và C4

- **Với `A3` (`training/w03_a3/`, `PR #17`):**
  - **Đã thống nhất:** `experiment_config.json` khớp `100%` `FeatureSpec` cho `hcrl_frame_18` (`18f`) và `mock_10` (`10f`) cùng `class_order` (`5` lớp + `2` lớp); `fedavg_demo.py` (`fedavg()`, `select_best_checkpoint()` theo `max macro_f1` + `min val_loss`, fallback giữ `previous_weights` khi `S(t)` rỗng) đã ánh xạ nguyên vẹn vào `fl_contract.md` §5; `Phase2Evaluator` khóa `checkpoint_frozen=True` cho `Test`.
  - **Xung đột phát hiện (`CONFLICT_DETECTED`):** Đối chiếu trực tiếp `P1-W3-A3/configs/w03_a3/experiment_config.json` (L67–71, L93–97, L113–126) cho thấy `A3` đang liệt kê **`payload_changed_bytes`** thay cho **`global_iat`** trong `b2_baseline_a_23`/`b2_baseline_b_22` (khác với `A2 feature_config.py` và `B2 feature_extraction_spec_v1.md`), đồng thời `excluded_leakage_columns` dùng `is_shared_tail` thay cho `extra_field`. Cần A3 đồng bộ lại `experiment_config.json` trước khi khóa `v1.0-locked` (`P2-W4-A3`).
  - **Cần đồng bộ tiếp:** Nối thực tế dự đoán đầu ra `logits` `(B, C)` từ mô hình `A2` sang `Phase2Evaluator` và mở `training_origin="REAL"` sau khi Mentor chốt `D-01`.
- **Với `C3` (`docs/blockchain/hash_contract.md Draft v0.2`, `PR #16`):**
  - **Đã thống nhất:** Cấu trúc `ClientUpdatePackage` trong `fl_contract.md` tương thích về mặt ngữ nghĩa với `C3` và đã bổ sung bảng ánh xạ trường 1–1 (`client_id ↔ participant_id`, `weights_sha256 ↔ weights_hash`, `submitted_at_utc ↔ timestamp`, kèm `contract_version="v2"`, `hash_algorithm`, `serialization_version`).
  - **Chờ hoàn thiện:** Chốt giao thức byte **`sgod-torch-bin-v1`** (`P2-W4-C3`, hạn `13/12`), đóng `run_b2_validation.py` dòng `63, 66` (`IR-02`), và B2 xác nhận thay đổi `src/preprocessing/pipeline.py` trên `PR #16`.
- **Với `C4` & `A4`:**
  - **Chờ xử lý gấp (`CARRY-OVER-P1`):** Repo `main` hiện chưa merge `PR #15` (`B3`), `PR #16` (`C3`), `PR #17` (`A3`), `PR #19` (`C2`), `PR #18` (`B1 W04`), nhánh `A2` (`75f8886`), nhánh `A1` (`136ed26`), và chưa thấy gói `A4 V1.1` trên GitHub. Đồng thời `infrastructure/Dockerfile` trên cả `main` lẫn `PR #6` (`feature/P1-W2-C4-env-smoketest`, lưu ý `git diff --diff-filter=D origin/main...pr6` xác nhận `0` tệp bị xóa trên `main`, nhưng nhánh đã tách cũ nên cần rebase/đóng trước khi cập nhật) vẫn ghi `python:3.9-slim` trong khi mã nguồn `A2/A3/B2/C1/C2` dùng cú pháp Python `>= 3.10` (`type | None`).

---

## 4. Ma trận Tổng hợp Trạng thái Đồng bộ Liên nhóm

| Nhóm nội dung | Đã thống nhất (`ALIGNED`) | Xung đột phát hiện (`CONFLICT`) | Chờ xác nhận (`PENDING`) |
|---|---|---|---|
| **Dataset & Nguồn** | Thống nhất số liệu HCRL (`17.558.346` hợp lệ, `891.068×4` shared tail), B1 `K1/K2/K3` | — | **`PENDING_MENTOR`:** `D-01` (HCRL license vs `can-train-and-test`), `DEC-002` (`exclude` mặc định) |
| **Schema & Provenance** | `16` cột nền + `2` metadata (`Schema 1.0.0`), chuẩn `LF` (`.gitattributes`), `within_dlc_missing=reject` ở code | **Lệch `source_line`: `0-based` (`B1 W04`/`B2`) vs `1-based` (`C1`/`C2`)**; lệch `observed`/`inferred` vs `observed_flag`/`inferred_from_source` (`BLK-001`) | **`PENDING_MENTOR`:** `DEC-005` (`label_provenance`) · **`PENDING_B2`:** `IR-06` tài liệu · **`PENDING_C2_B3`:** đồng bộ `source_line` offset |
| **Feature & Scaling** | Thứ tự cột `18f` (`hcrl_frame_18`) và `10f` (`mock_10`) giữa `A2` và `A3`; `23f/22f` giữa `A2` và `B2`; cấm cột rò rỉ | `C1`/`C2` mới xuất/đọc `hcrl_frame_18` (`18f`), chưa có `23f`/`22f`; **`A3 experiment_config.json` dùng `payload_changed_bytes` thay cho `global_iat` ở `23f`/`22f` (lệch với `A2`/`B2`)**; scaling mới áp cho `iat` trong `timing.csv` | **`PENDING_MENTOR`:** `DEC-007` (chọn `18f`/`23f`/`22f` + FL scaling), `DEC-009` (độ dài cửa sổ `L`) · **`PENDING_C2_B3`:** hỗ trợ `23f/22f` nếu chọn · **`PENDING_A3`:** đồng bộ `global_iat` |
| **Model Interface** | Tensor `(B,F)/(B,L,F)` `float32`, `y int64 (B,)`, `logits (B,C)`, cặp `.pt` + `.meta.json`, `weights_only=True`, `model_signature` | — | **`PENDING_MENTOR`:** `D-02` (`MLP` vs `1D-CNN` vs `Hybrid CNN-BiLSTM`), `DEC-003` (`5` lớp vs `2` lớp) · **`PENDING_C2_B3`:** xử lý buffer `BatchNorm` |
| **FL Contract & Hashing** | Vòng đời Round, `(W_k, n_k)` thực tế, `FedAvg` + fallback `S(t)=∅`, `checkpoint_frozen`, 11 mã lỗi, metadata khóa `(task_id, round_id, client_id, update_id, model_version)` | — | **`PENDING_MENTOR`:** `D-05` (`gRPC` vs `REST`), `DEC-004` (`K=3..5`, `Dirichlet α`), `DEC-008` (`Split`), `D-06` (`Krum/Median` GĐ3) · **`PENDING_C3_A2_A1`:** byte spec `sgod-torch-bin-v1` |
| **Kho Git & Môi trường** | `A2` đã tách sạch sang `src/a2_input_spec/`, `A3` sang `training/w03_a3/`, `B1 W04` sang `src/partition/` | `Dockerfile` dùng `python:3.9-slim` không chạy được cú pháp `>=3.10`; `PR #15` (`B3`) và `PR #6` (`C4`) tách nhánh cũ trước các commit mới trên `main` (`0` tệp bị xóa theo 3-dot diff, cần rebase để chạy test đồng bộ) | **`PENDING_C4`:** gộp toàn bộ PR vào `main`, nâng `Dockerfile` lên `Python 3.11+`, chốt `requirements.txt` (`torch`, `flwr`) |
