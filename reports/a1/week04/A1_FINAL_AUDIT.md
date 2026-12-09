# SGOD-P2-W4-A1 · FINAL AUDIT REPORT (`A1_FINAL_AUDIT.md`)

| Thuộc tính | Giá trị kiểm định |
|---|---|
| **Phạm vi Audit** | Toàn bộ 6 tệp hồ sơ A1 Tuần 4 tại `SGOD_Tuan_4/A1/` (`model_interface.md`, `fl_contract.md`, `A1_CROSS_TEAM_ALIGNMENT.md`, `DEMO_CHECKLIST_PHASE2_v1.md`, `A1_CHANGELOG.md`, `README.md`) |
| **Thời điểm thực hiện** | `2026-12-05 19:25 (+07:00)` |
| **Phương pháp kiểm chứng** | Đọc trực tiếp cả 6 tệp A1 và đối chiếu cấp dòng mã nguồn/cấu hình thực tế trên `SGOD tuần 3/` (`WEEK3_DELIVERABLES/` + `SGOD-Group6-IDS` gồm `origin/main`, `PR #6`, `#15`, `#16`, `#17`, `#18`, `#19`, nhánh `A1`/`A2`), `SGOD_Tuan_1/`, `SGOD_Tuan_2/`. |
| **Quy ước nguồn bằng chứng** | **`VERIFIED_DIRECTLY`** (đã đọc trực tiếp file nguồn/code trong workspace) \| **`REPORTED_BY_OTHER_TEAM`** (chỉ ghi nhận theo báo cáo/tài liệu nhóm khác, chưa tự chạy lại code ngoài phạm vi A2) |
| **Kết luận sau xử lý lỗi** | **`READY_WITH_OPEN_CONFLICTS_AND_PENDING_DECISIONS`** *(Không tự nhận nhất quán 100% do còn xung đột kỹ thuật liên nhóm `source_line`, `A3 global_iat/payload_changed_bytes`, `C1/C2` khóa `18f`, `Dockerfile 3.9`, và các quyết định `PENDING_MENTOR`)* |

---

## 1. Hạng mục Đạt Kiểm định (`PASS`)

| Mã Audit | Nội dung kiểm tra | Bằng chứng đối chiếu trực tiếp & Phân loại nguồn | Kết quả |
|---|---|---|---|
| **`AUD-01`** | **`model_interface.md` — Input/Output Tensor & Dtype** | `X: float32 (B, F)` / `(B, L, F)`, `y: int64 (B,)`, `logits: float32 (B, C)` khớp trực tiếp `A2 tensor_validation.py` (`L15-174`, `L278-279`), `C2 W3Dataset` (`src/w3_loader.py` `L65-72`), `C1 docs/W3-C1.md` (`L75-85`). [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-02`** | **`model_interface.md` — Feature Order 4 Profile** | Khớp từng cột cho `hcrl_frame_18` (`18f`), `b2_baseline_a_23` (`23f`), `b2_baseline_b_22` (`22f`), `mock_10` (`10f`) với `src/a2_input_spec/feature_config.py` (`L110-250`) và `B2 feature_extraction_spec_v1.md` (`L1-80`, `Baseline-A 23`, `Baseline-B 22`). [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-03`** | **`model_interface.md` — Label Mapping, `state_dict`, Checkpoint `.pt`, `model_signature`** | Khớp `A2 label_mapping.py` (`L114-140`), `C2 w3_loader.py` (`L51-59`: binary `"Normal"/"Attack"`, multiclass lowercase `normal..rpm`), `weights_only=True`, CPU `float32` `OrderedDict`, và `model_signature` SHA-256 ngăn lai ghép client. [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-04`** | **`fl_contract.md` — `G3/G4`, `FedAvg`, `weighted_loss_preserve_raw_nk`, `BatchNorm`, `Round ID/Client ID/Model Version`, `11` mã lỗi** | Công thức `FedAvg`, kiểm tra `type(n_k) is int and n_k > 0`, cấm SMOTE làm sai `n_k`, fallback giữ `W_{t-1}` khi `S(t) = ∅` khớp chính xác `P1-W3-A3/training/w03_a3/fedavg_demo.py` (`L10-55`); quy tắc `BatchNorm` buffers gắn `PENDING_C2_B3`; luồng `G3/G4` kế thừa đúng `SGOD_A1_W02_Ra_giao_dien.md` (`L17-20`). [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-05`** | **Không tự ý chốt quyết định thuộc Mentor / nhóm khác** | Toàn bộ lựa chọn `D-01`, `D-02`, `D-05`, `D-06`, `DEC-002..009`, `K=3..5`, độ dài `L`, scaling Non-IID, `BatchNorm` buffers và `sgod-torch-bin-v1` đều giữ trạng thái **`PENDING_MENTOR`** / **`PENDING_C2_B3`** / **`PENDING_C3_A2_A1`** (`63` thẻ đánh dấu). [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-06`** | **`DEMO_CHECKLIST_PHASE2_v1.md` — Đủ `23` hạng mục (`7` nhóm), điều kiện `PASS` & trạng thái trung thực** | Đếm trực tiếp trong `DEMO_CHECKLIST_PHASE2_v1.md`: `DC-ENV-01..04` (`4`), `DC-DATA-01..05` (`5`), `DC-MOD-01..03` (`3`), `DC-FL-01..04` (`4`), `DC-CKPT-01..02` (`2`), `DC-EVAL-01..03` (`3`), `DC-BC-01..02` (`2`) = **`23` mục**; mọi hạng mục chưa chạy đều giữ `NOT_STARTED`/`BLOCKED`/`IN_PROGRESS`. [`VERIFIED_DIRECTLY`] | **PASS** *(sau khi vá `FAIL-04`)* |
| **`AUD-07`** | **Đối chiếu xung đột liên nhóm trọng yếu (`source_line`, `18f`, `B2 IR-06/BLK-001`, `C4 Dockerfile`)** | Đã xác minh trực tiếp trong mã nguồn: `B1 W04` (`src/partition/build_index.py` `L10`, `client_io.py` `L2-3`) dùng `source_line` **`0-based`**, trong khi `C1` (`src/c1_cleaner.py`, `docs/W3-C1.md`) và `C2` (`src/w3_loader.py` `L106`) dùng **`1-based`**; `C1/C2` khóa cứng `hcrl_frame_18` (`18f`); `B2 feature_extraction_spec_v1.md` §6.2 (`L147-148`) ghi `NaN→0, mask=1`; `B2 pipeline.py` (`L373`) chỉ nhận `'observed'|'inferred'`; `C4 Dockerfile` (`main` & `PR #6`) vẫn là `python:3.9-slim`. [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-08`** | **Liên kết Markdown & Bảo mật đường dẫn** | Kiểm tra regex toàn bộ liên kết nội bộ trong `SGOD_Tuan_4/A1/*.md`: **`BROKEN_MD_LINKS = 0`**, **`PRIVATE_PATH_LEAKS = 0`**. [`VERIFIED_DIRECTLY`] | **PASS** |
| **`AUD-09`** | **Rà soát độc lập `v1.0.2` (cùng A2)** | Xác minh `git diff --diff-filter=D origin/main...pr15` và `origin/main...pr6` (3-dot merge-base) đều ghi nhận **`0` tệp bị xóa trên `main`** (đã đính chính từ diff 2-dot thành khuyến nghị rebase); bổ sung `weighted_loss_preserve_raw_nk` trong `fl_contract.md` §4.1; làm sạch công thức LaTeX thô và dấu chấm than trong văn xuôi. [`VERIFIED_DIRECTLY`] | **PASS** |

---

## 2. Hạng mục Phát hiện Lỗi (`FAIL`) & Cách Xử lý

Quá trình đối chiếu trực tiếp mã nguồn đã phát hiện **3 lỗi sai lệch thực tế (`FAIL-01`..`FAIL-03`)** trong bản thảo ban đầu + **1 lỗi đếm số lượng (`FAIL-04`)** giữa các tài liệu A1:

| Mã Lỗi | Tài liệu & Vị trí phát hiện | Mô tả sai lệch thực tế khi đối chiếu mã nguồn | Cách xử lý đã thực hiện | Trạng thái sau sửa |
|---|---|---|---|---|
| **`FAIL-01`** | `model_interface.md` §4 (`L100-101`) & `A1_CROSS_TEAM_ALIGNMENT.md` §1 (`L20`) | Ghi nhầm `source_id`, `row_index` vào danh sách `12` cột `EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS` và trích dẫn nguồn `A2 schema.py`. Đối chiếu thực tế `src/a2_input_spec/feature_config.py` (`L52-65`) gồm: `timestamp, flag_raw, label, attack_type, source_file, source_line, label_provenance, segment_id, record_id, source_node, extra_field, split` (gồm **`label`** và **`extra_field`**, không có `source_id`/`row_index`). | Đã sửa trực tiếp `model_interface.md` (`L100-102`) và `A1_CROSS_TEAM_ALIGNMENT.md` (`L20`) khớp chính xác `feature_config.py` `L52-65` + ghi nhận `mapped_label` (C1/C2) và `is_shared_tail` (`A3`). | **FIXED_AND_VERIFIED** |
| **`FAIL-02`** | `model_interface.md` §4 (`L91`) & `A1_CROSS_TEAM_ALIGNMENT.md` §3 (`L51`) | Khẳng định `A3 experiment_config.json` *"khớp `100%` `FeatureSpec` (`18f/23f/22f`)"* là **SAI**. Kiểm tra trực tiếp `P1-W3-A3/configs/w03_a3/experiment_config.json` (`L67-71`, `L93-97`) cho thấy `A3` đặt **`payload_changed_bytes`** thay cho **`global_iat`** trong `b2_baseline_a_23` và `b2_baseline_b_22` (chỉ `hcrl_frame_18` và `mock_10` khớp `100%` với `A2`). | Đã đính chính trong `model_interface.md` (`L91`) và thêm mục **`CONFLICT_DETECTED`** tại `A1_CROSS_TEAM_ALIGNMENT.md` §3 & §4 yêu cầu A3 đồng bộ `global_iat` trước `v1.0-locked` (`P2-W4-A3`). | **FIXED_AND_VERIFIED** |
| **`FAIL-03`** | `fl_contract.md` §4.2 (`L99-116`) & `A1_CROSS_TEAM_ALIGNMENT.md` §3 (`L54`) | Ghi `ClientUpdatePackage` *"khớp hoàn toàn các trường định danh của C3"* nhưng thực tế `fl_contract.md` dùng tên `weights_sha256`, `client_id`, `submitted_at_utc` trong khi `C3 docs/blockchain/hash_contract.md Draft v0.2` (`L180-200`) dùng **`weights_hash`**, **`participant_id`**, **`timestamp`**, kèm **`contract_version: "v2"`**, **`hash_algorithm`**, **`serialization_version`**. | Đã bổ sung bảng ánh xạ trường 1–1 vào `fl_contract.md` (§4.2) và đính chính cách diễn đạt tại `A1_CROSS_TEAM_ALIGNMENT.md` §3. | **FIXED_AND_VERIFIED** |
| **`FAIL-04`** | `DEMO_CHECKLIST_PHASE2_v1.md`, `A1_CHANGELOG.md`, `README.md` | Ghi văn bản mô tả *"gồm `19` hạng mục"*, nhưng đếm thực tế các dòng bảng trong `DEMO_CHECKLIST_PHASE2_v1.md` là **`23` hạng mục** (`4+5+3+4+2+3+2 = 23`: `DC-ENV-01..04`, `DC-DATA-01..05`, `DC-MOD-01..03`, `DC-FL-01..04`, `DC-CKPT-01..02`, `DC-EVAL-01..03`, `DC-BC-01..02`). | Đã sửa số `19` → `23` tại `README.md` (`L18`) và `A1_CHANGELOG.md`. | **FIXED_AND_VERIFIED** |

---

## 3. Phân tách Nguồn Xác minh (`VERIFIED_DIRECTLY` vs `REPORTED_BY_OTHER_TEAM`)

| Thành phần | Mức độ xác minh của Audit A1 | Chi tiết |
|---|---|---|
| `A2` (`src/a2_input_spec/`, `tests/`) | **`VERIFIED_DIRECTLY`** *(kết hợp kết quả chạy pytest từ phiên tích hợp `04/12`)* | Đã đọc trực tiếp `feature_config.py`, `label_mapping.py`, `tensor_validation.py`, `sanity_check.py`; kết quả `19/19`, `79/79`, `310 passed / 1 skipped` đến từ log chạy thực tế `04/12/2026`. |
| `A3` (`P1-W3-A3/`, `PR #17`) | **`VERIFIED_DIRECTLY` (nội dung code/config)** \| **`REPORTED_BY_OTHER_TEAM` (`41/41` log)** | Đã đọc trực tiếp `experiment_config.json`, `fedavg_demo.py`, `Bao_cao_A3_W03...md`; kết quả `41/41` ghi nhận từ `results/w03_a3/test_results.txt` của A3 (chưa tự chạy lại `pytest` riêng cho `A3` ở phiên Tuần 4 này). |
| `B1` (`W03 PR #5` & `W04 PR #18`) | **`VERIFIED_DIRECTLY` (code/handoff)** \| **`REPORTED_BY_OTHER_TEAM` (`6/6`, `47` test)** | Đã đọc trực tiếp `B1_W03_data_quality_report.md`, `W04-B1_HANDOFF.md`, `build_index.py`, `client_io.py`, `partition_config.json`; kết quả test ghi nhận theo log của B1. |
| `B2` (`W03 PR #12`) | **`VERIFIED_DIRECTLY` (code/docs)** \| **`REPORTED_BY_OTHER_TEAM` (`166/166`)** | Đã đọc trực tiếp `feature_extraction_spec_v1.md`, `pipeline.py`, `can_parser.py`, `BLOCKERS.md`, `PROGRESS.md`. |
| `B3` (`W03 PR #15`) | **`VERIFIED_DIRECTLY` (diff/docs)** \| **`REPORTED_BY_OTHER_TEAM` (`3/3`)** | Đã đọc trực tiếp `README_W03_B3.md`, `review_report_v1.md`, `tensor_dataloader_review.md` và xác minh `origin/main...pr15` (`0` tệp bị xóa trên `main`, khuyến nghị rebase trước khi merge). |
| `C1` (`W03 PR #14`) & `C2` (`W03 PR #19`) | **`VERIFIED_DIRECTLY` (code/docs)** \| **`REPORTED_BY_OTHER_TEAM` (`118 PASS`, `55` test C2)** | Đã đọc trực tiếp `w3_c1.py`, `c1_cleaner.py`, `W3-C1.md`, `w3_loader.py`, `W3-LOADER-HANDOVER.md`; kết quả test ghi nhận theo log/báo cáo của C1 và C2. |
| `C3` (`PR #13`, `PR #16`) & `C4` (`PR #6`) | **`VERIFIED_DIRECTLY` (code/docs/diff)** \| **`REPORTED_BY_OTHER_TEAM` (`31/31`)** | Đã đọc trực tiếp `hash_contract.md` (`Draft v0.2`), `run_b2_validation.py` (`L55-75`), `PR #6` (`Dockerfile 3.9`, `0` tệp bị xóa trên `main` theo 3-dot diff, nhánh tách cũ cần rebase/đóng). |
| `A4` (`V1.1`) | **`REPORTED_BY_OTHER_TEAM` (chưa có trên GitHub)** | Ghi nhận qua `A1-W3-01` (`12/12` kiểm thử, `22/22` SHA-256); chưa kiểm chứng trực tiếp tệp `A4 V1.1` trong bản clone GitHub `Toann06/SGOD-Group6-IDS`. |

---

## 4. Tổng hợp Hạng mục `PENDING` / `BLOCKED` trước Cổng Tuần 4 (`09/12–13/12`)

1. **`PENDING_MENTOR` (Bắt buộc chốt để mở khóa triển khai cố định):** `D-01`, `D-02`, `D-05`, `D-06`, `DEC-002..DEC-009` (đặc biệt `D-02` kiến trúc mô hình, `DEC-007` profile `18f/23f/22f` + scaling FL, `DEC-003` `5` lớp vs `2` lớp, `DEC-004` số client `K` & `Dirichlet α`).
2. **`CONFLICT` & `BLOCKED` Kỹ thuật Liên nhóm:**
   - Lệch `source_line` **`0-based` (`B1 W04`/`B2`) vs `1-based` (`C1`/`C2`)** (`PENDING_C2_B3` & `B1/C1`).
   - Lệch `A3 experiment_config.json` (`payload_changed_bytes`) vs `A2/B2` (`global_iat`) ở `23f/22f` (`PENDING_A3`).
   - `C1/C2` mới khóa cứng `hcrl_frame_18` (`18f`), chưa xuất/đọc `23f/22f` và chưa chạy full HCRL để đóng `2 SKIP` ở `A2` (`PENDING_C2_B3`).
   - `BatchNorm` buffers trong `FedAvg` (`PENDING_C2_B3`) và chuẩn byte `sgod-torch-bin-v1` (`PENDING_C3_A2_A1`).
   - `B2` tồn đọng `BLK-001` (`observed`/`inferred` vs `observed_flag`/`inferred_from_source`) và `IR-06` (`feature_extraction_spec_v1.md` §6.2).
   - `C4` chưa hợp nhất các PR sạch lên `main` (`PR #15` & `PR #6` tách nhánh cũ cần rebase, `Dockerfile` còn `python:3.9-slim`), và `A4 V1.1` chưa có trên GitHub.

---

## 5. Kết luận Mức độ Sẵn sàng Bàn giao Reviewer

- **Trạng thái cuối cùng:** **`READY_FOR_REVIEW_WITH_OPEN_CONFLICTS_AND_PENDING_DECISIONS`**
- **Đánh giá trung thực:** Bộ tài liệu A1 Tuần 4 (`model_interface.md`, `fl_contract.md`, `A1_CROSS_TEAM_ALIGNMENT.md`, `DEMO_CHECKLIST_PHASE2_v1.md`, `A1_CHANGELOG.md`, `README.md`) **đủ chất lượng để bàn giao Reviewer và đưa lên ClickUp trước hạn `13/12/2026`** đối với toàn bộ phần khung giao diện, giao thức FL, đối chiếu liên nhóm và checklist kiểm định — **với 2 lưu ý bắt buộc:**
  1. Toàn bộ **`4` lỗi thực tế phát hiện trong audit (`FAIL-01`..`FAIL-04`) đã được sửa trực tiếp và xác minh lại** (`0` liên kết gãy, `0` đường dẫn cá nhân rò rỉ).
  2. Không tuyên bố hệ thống liên nhóm đã đồng bộ `100%`: Reviewer cần xác nhận hướng xử lý các xung đột mở (`source_line` `0/1-based`, `A3 global_iat`, `C1/C2 18f`, `PR #15/#6`, `Dockerfile 3.9`) và các quyết định `PENDING_MENTOR` trước cổng `09/12`–`11/12/2026`.
