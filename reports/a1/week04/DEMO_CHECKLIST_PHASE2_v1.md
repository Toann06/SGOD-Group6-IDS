# SGOD-P2-W4-A1 · CHECKLIST NGHIỆM THU & DEMO GIAI ĐOẠN 2 (`DEMO_CHECKLIST_PHASE2_v1.md`)

| Thuộc tính | Giá trị |
|---|---|
| **Mã nhiệm vụ** | `P2-W4-A1` *(Mở rộng chi tiết từ khung `DM2-01..DM2-04` trong `A1-W3-02 V1.1`)* |
| **Phiên bản** | `v1.0` (`05/12/2026` — mốc Demo Giai đoạn 2 dự kiến: `02–03/01/2027`, Feature Freeze `31/12/2026`) |
| **Quy ước trạng thái** | `READY` (hợp đồng/kiểm tra nền sẵn) · `IN_PROGRESS` · `BLOCKED_PENDING_MENTOR` · `BLOCKED_PENDING_C2_B3` · `BLOCKED_PENDING_C4` · `NOT_STARTED` |

> [!NOTE]
> Checklist này phân rã chi tiết toàn bộ điều kiện kiểm định cho Demo Giai đoạn 2 (`IDS + Federated Learning`). Không đánh dấu `PASS` cho bất kỳ hạng mục thực nghiệm nào khi chưa có log chạy thực tế trên mã nguồn hợp nhất.

---

## 1. Nhóm Môi trường & Kho Mã nguồn (`DC-ENV`)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-ENV-01`** | Hợp nhất các nhánh Tuần 3 vào `main` (`A1, A2, A3, A4, B3, C2, C3`) và gắn tag phát hành | `0` xung đột merge trên `main`; đủ mọi module (`src/a2_input_spec`, `training/w03_a3`, `src/preprocessing`, `src/w3_c1.py`, `src/w3_loader.py`, `src/partition`, `src/data_validation`) | `git log main`, danh sách PR đã merge, release tag `v1.0-phase2` | **C4**, **A1** | `BLOCKED_PENDING_C4` *(PR #15, #16, #17, #18, #19 + nhánh A1/A2/A4 chưa merge `main`)* |
| **`DC-ENV-02`** | Khóa phiên bản Python (`3.11`/`3.12`), `requirements.txt` & `infrastructure/Dockerfile` | Không còn `python:3.9-slim`; cài đặt sạch `numpy`, `pandas`, `scikit-learn`, `torch`, `flwr`, `pytest` và chạy xanh `smoke_test.py` | Log `docker build` / `.venv install` + `smoke_test.py` exit `0` | **C4** | `BLOCKED_PENDING_C4` *(hiện `Dockerfile` còn `3.9-slim`, `PR #6` chưa gộp)* |
| **`DC-ENV-03`** | Bộ kiểm thử hồi quy chéo toàn repo | `pytest` toàn kho đạt `100% PASS` (không có lỗi `ImportError` chéo giữa các nhóm) | `outputs/sanity_check/pytest_cross_repo_all.txt` | **C4**, **A2**, **C3** | `IN_PROGRESS` *(A2 nhánh `75f8886` đã đạt `310 passed, 1 skipped` trước khi merge thêm `PR #15..19`)* |
| **`DC-ENV-04`** | Khởi chạy cụm Demo `1 FL Server + >= 2 Client` qua cấu hình chuẩn / `compose.yaml` | Lệnh chạy chuẩn theo `RUNBOOK.md` dựng đủ container/tiến trình Server + Client ổn định, không tràn RAM (`R2-06`) | `compose.yaml`, `RUNBOOK.md`, log khởi động cụm | **C4**, **C2**, **B3** | `NOT_STARTED` *(kế hoạch Tuần 4–7)* |

---

## 2. Nhóm Dữ liệu, Pipeline & Phân vùng FL (`DC-DATA`)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-DATA-01`** | Chốt pháp lý dữ liệu (`D-01`), shared tail (`DEC-002`), bài toán nhãn (`DEC-003`), provenance (`DEC-005`) & profile (`DEC-007`) | Có biên bản xác nhận của Mentor (`06/12`); khóa thống nhất token `label_provenance` (`BLK-001`) và đồng bộ `IR-06` | Biên bản họp chốt quyết định Mentor + commit cập nhật `B2` | **A1**, **B1**, **B2**, **Mentor** | `BLOCKED_PENDING_MENTOR` |
| **`DC-DATA-02`** | Xuất dữ liệu sạch toàn tập HCRL (`13,99M` dòng sau `exclude`) qua pipeline `C1 → C2` đúng `feature_profile` đã duyệt | Sinh đủ `{train,val,test}/{X.npy, y.npy, metadata.csv, report.json}` với `0 NaN/Inf`, bảo toàn thứ tự thời gian & `StandardScaler` fit `Train-only` | Log CLI `w3_c1.py` / pipeline `C2`, `report.json`, `scaler.json` | **C1**, **C2** | `BLOCKED_PENDING_MENTOR` & `BLOCKED_PENDING_C2_B3` *(chờ `DEC-007` & full run)* |
| **`DC-DATA-03`** | Đóng `2 SKIP` cuối cùng trên `A2 Sanity Check` bằng đầu ra khóa của Nhóm C | `python examples/sanity_check_input_tensor.py --c1-c2-output <c1_c2_dir>` đạt **`0 FAIL / 0 SKIP`**, xác minh `INP-05` purge gap & `IR-07` | `sanity_check_summary.json` (`0 FAIL, 0 SKIP`), `array_sha256` | **A2**, **C2** | `BLOCKED_PENDING_C2_B3` *(công cụ `A2` đã sẵn sàng, chờ bản xuất full của C1/C2)* |
| **`DC-DATA-04`** | Đồng bộ khóa `(source_file, source_line)` giữa `B1 W04` (`0-based`) và `C1/C2` (`1-based`) + chia phân vùng `K` client `Train-only` | `0` sai lệch index khi join; `verify_partitions.py` xác nhận `0` giao cắt `(source_file, source_line)` giữa mọi Client `Train` với `Val` và `Test`; sinh `partition_manifest.json` + `SHA-256` cho `IID` & `Non-IID` | `partition_map.json`, `checksums.sha256`, log kiểm định `0` overlap | **B1**, **B2**, **B3**, **C1/C2** | `BLOCKED_PENDING_C2_B3` *(phát hiện lệch `0-based` vs `1-based` ở `A1_CROSS_TEAM_ALIGNMENT.md`)* |
| **`DC-DATA-05`** | Kiểm định PyTorch DataLoader (`W3Dataset` / `C2`) cho cả `frame_2d` `(B, F)` & `sequence_3d` `(B, L, F)` | Không có cửa sổ `3D` nào vượt `source_file`, thiếu `source_line`, `gap > 1.0s` hoặc ranh giới split; `dtype` đúng `float32`/`int64` | Log `pytest tests/test_w3_loader.py` trên dữ liệu khóa | **C2**, **B3** | `IN_PROGRESS` *(`C2 PR #19` đạt `55` test cho `18f`; chờ mở rộng `23f/22f` nếu `DEC-007` chọn)* |

---

## 3. Nhóm IDS Model (`DC-MOD`)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-MOD-01`** | Khóa `model_interface.md` & chọn kiến trúc (`MLP` baseline, mở rộng `1D-CNN` / `LSTM`) theo `D-02` | Mentor chốt `D-02` & `DEC-007`; các nhóm `A2`, `B3`, `C2`, `C3` ký xác nhận hợp đồng `model_interface.md` | Biên bản duyệt nội bộ `P2-W4-A1` + chữ ký xác nhận các bên | **A1**, **A2**, **B3**, **C2** | `BLOCKED_PENDING_MENTOR` |
| **`DC-MOD-02`** | Thực thi đúng chữ ký `SGODIDSModel.forward(x) -> logits (B, C)` & `validate_model_output_contract()` | Output `logits` đạt `shape == (B, C)`, `dtype == float32`, `0 NaN/Inf`; vượt test trên cả `frame_2d` lẫn `sequence_3d` (nếu dùng chuỗi) | Unit test mô hình trong `tests/`, smoke forward log | **A2** | `NOT_STARTED` *(chờ `P2-W4-A2` sau khi chốt `D-02`)* |
| **`DC-MOD-03`** | Huấn luyện baseline tập trung (`CFG-0`) tối thiểu `1` epoch (Tuần 4) và đủ 3 seeds `[42, 43, 44]` (Tuần 5–6) | Hội tụ ổn định trên `Train`; đánh giá trên `Val`; thực hiện cặp đối chứng ablation `23f` vs `22f` (nếu chọn temporal) chống shortcut `B1 K3` | Training logs, loss/F1 curves, bảng so sánh `23f vs 22f` | **A2**, **A3** | `NOT_STARTED` |

---

## 4. Nhóm FL Client, Server & Model Update (`DC-FL`)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-FL-01`** | Chốt `fl_contract.md` (`D-05` gRPC vs REST, `K` client `DEC-004`, xử lý buffers `BatchNorm`) | Mentor chốt `D-05`, `DEC-004`; `B3` & `C2` xác nhận schema `GlobalWeightsPackage` & `ClientUpdatePackage` | Xác nhận của `B3`, `C2`, `A1` trên `fl_contract.md` | **A1**, **C2**, **B3** | `BLOCKED_PENDING_MENTOR` & `BLOCKED_PENDING_C2_B3` |
| **`DC-FL-02`** | Kết nối thông prototype `1 FL Server (C2) ↔ >= 2 Client (B3)` qua cổng `G3/G4` | Server phát `W_0` kèm `model_signature`; Client train cục bộ trên phân vùng `Train` và trả `(W_k, n_k)` đúng `n_k > 0` nguyên | Log chạy prototype Server & Client (`11/12` gate) | **B3**, **C2** | `NOT_STARTED` |
| **`DC-FL-03`** | Kiểm định tổng hợp `FedAvg` theo `n_k` thực tế & cơ chế xử lý lỗi | Server từ chối chính xác mẫu inject lỗi (`ERR_NONFINITE_WEIGHTS`, `ERR_SHAPE_MISMATCH`, `ERR_SIGNATURE_MISMATCH`, `ERR_INVALID_NUM_SAMPLES`, `ERR_STALE_OR_WRONG_ROUND`, `ERR_DUPLICATE_CLIENT_UPDATE`); giữ `W_{t-1}` khi `S(t) = ∅` | Log unit/integration test `FedAvg` & negative fault-injection | **C2**, **A3**, **A4** | `NOT_STARTED` *(mới có unit test hàm toán `fedavg()` ở `A3`)* |
| **`DC-FL-04`** | Chạy trọn phiên FL đa vòng (`CFG-A`, `K >= 3`, khuyến nghị `K = 5`) cho cả `IID` và `Non-IID` (`Dirichlet α = 0.5`) | Hội tụ ổn định trên nhiều vòng học (`round_id` liên tục `1..T`); ghi tách lớp `ids_inference_ms`, `fl_communication_ms`, `bytes_tx/rx` | Đồ thị hội tụ FL theo vòng, log metrics đa hạt giống | **B3**, **C2**, **A3** | `NOT_STARTED` |

---

## 5. Nhóm Checkpoint & Quản lý Phiên bản (`DC-CKPT`)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-CKPT-01`** | Lưu checkpoint chuẩn cặp `<name>.pt` + `<name>.meta.json` theo `max val macro_f1` (tie-break `min val_loss`) | Đủ toàn bộ trường bắt buộc trong `.meta.json` (`model_signature`, `feature_order`, `class_order`, `split_manifest_sha256`, `state_dict_sha256`, `checkpoint_frozen`) | Cặp file mẫu trong `checkpoints/` (`v1.0-phase2`) + `model_card.md` | **A2**, **C2** | `NOT_STARTED` |
| **`DC-CKPT-02`** | Thực thi `verify_checkpoint()` bằng `torch.load(..., weights_only=True)` | Nạp sạch trên CPU `float32`; từ chối `100%` các probe sửa hash, sai `model_signature`, sai shape hoặc chứa `NaN` | Log test `verify_checkpoint()` đạt `100%` | **A2**, **A3**, **C3** | `NOT_STARTED` |

---

## 6. Nhóm Kết quả Đánh giá IDS (`DC-EVAL`)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-EVAL-01`** | Chạy `Phase2Evaluator` (`A3 V1.1`) trên tập `Test` bị khóa (`checkpoint_frozen = True`) | `are_runs_comparable()` trả `True` khi so sánh `CFG-0` (Tập trung) vs `CFG-A` (`IID` vs `Non-IID` FL) và `23f` vs `22f` | `phase2_eval_report.json`, `comparison_table.csv` (lưu `SHA-256`) | **A3**, **A2** | `NOT_STARTED` *(khung `A3 V1.1` đã đạt `41/41` trên dữ liệu giả lập)* |
| **`DC-EVAL-02`** | Xuất đủ hệ chỉ số IDS và phân tách nguồn nhãn | Báo cáo đủ `Macro-F1`, `Weighted-F1`, `Accuracy`, `Benign FPR`, `FNR` từng lớp (`DoS, Fuzzy, Gear, RPM`), `AP`, `ROC-AUC`, ma trận nhầm lẫn chuẩn hóa, `observed` vs `inferred` (`mean ± std` trên 3 seeds `[42, 43, 44]`) | Báo cáo thực nghiệm GĐ2 + biểu đồ hội tụ / confusion matrix | **A3** | `NOT_STARTED` |
| **`DC-EVAL-03`** | Kiểm thử biên an toàn & kịch bản dự phòng Demo (`A4`) | Bộ test biên đầu vào/trọng số (`NaN/Inf`, OOB, `DLC` biên, sai thứ tự cột) đạt `100%`; sẵn sàng `phase2_demo_risks.md` | Báo cáo kiểm thử `A4` + kịch bản dự phòng | **A4** | `BLOCKED_PENDING_A4` *(chờ `A4 V1.1` lên kho chung)* |

---

## 7. Nhóm Sẵn sàng Blockchain — Chuẩn bị Giai đoạn 3 (`DC-BC`, chỉ phạm vi Interface & Serialization)

| ID | Nội dung kiểm tra | Điều kiện PASS | Bằng chứng yêu cầu | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| **`DC-BC-01`** | Khóa chuẩn tuần tự hóa nhị phân `sgod-torch-bin-v1` khớp `docs/blockchain/hash_contract.md` (`Draft v0.2`) | Hai lần serialize/deserialize độc lập trên cùng `state_dict` (kể cả khác OS/máy) cho ra chuỗi byte và `SHA-256` giống nhau tuyệt đối (`100%` bit-deterministic) | Unit test round-trip `sgod-torch-bin-v1` đạt `100%` | **C3**, **A2**, **A1** | `NOT_STARTED` *(hạn `13/12`, `P2-W4-C3`)* |
| **`DC-BC-02`** | Kiểm định tạo Metadata & `weights_sha256` trên checkpoint đóng băng `v1.0-phase2` | Sinh được JSON metadata hợp lệ chứa đủ `(task_id, model_id, model_version, round_id, client_id, num_samples, nonce, weights_sha256)` theo `hash_contract.md` | `hash_ready_gd3.md` + log đối chiếu SHA-256 trên checkpoint cuối GĐ2 | **C3**, **A1**, **A4** | `NOT_STARTED` *(chỉ chạy on-chain thực tế ở Tuần 8 Giai đoạn 3; giữ `OPTIONAL_PHASE3_PREP` nếu chưa bật node Blockchain ở Demo GĐ2)* |
