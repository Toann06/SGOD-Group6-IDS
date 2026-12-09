# SGOD – HỒ SƠ BÀN GIAO A1 TUẦN 4 (`SGOD-P2-W4-A1`)

- **Đề tài:** Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`)
- **Nhiệm vụ:** `P2-W4-A1` *(Giai đoạn 2 — Tuần 4: Khóa hợp đồng `model_interface.md`, `fl_contract.md`, đồng bộ liên nhóm `A/B/C` và Checklist Demo Giai đoạn 2)*
- **Vị trí thực hiện:** **A1** *(Trưởng Nhóm A — Kiến trúc hệ thống & Đồng bộ tích hợp)*
- **Mốc thời gian:** Khởi tạo `05/12/2026` · Cổng rà soát nội bộ `09/12` & `11/12/2026` · Deadline ClickUp `13/12/2026`
- **Trạng thái tổng thể:** **READY_FOR_REVIEW_WITH_OPEN_DECISIONS** *(Hoàn thiện toàn bộ khung đặc tả và kiểm tra nhất quán chéo dựa trên dữ liệu Tuần 1–3 & W04-B1; giữ nguyên các quyết định mở ở trạng thái `PENDING_MENTOR` / `PENDING_C2_B3` theo đúng kỷ luật dự án)*

---

## 1. Danh mục Tệp Bàn giao (`SGOD_Tuan_4/A1/`)

| Tệp tài liệu | Mục đích & Nội dung cốt lõi | Trạng thái |
|---|---|---|
| **[model_interface.md](model_interface.md)** | Đặc tả giao diện mô hình IDS (`v1.0-draft-aligned`): kiến trúc ứng viên `MLP`/`1D-CNN`/`Hybrid CNN-BiLSTM` (`PENDING_MENTOR`), tensor `(B, F)` / `(B, L, F)` `float32`, `y int64 (B,)`, `logits (B, C)`, feature dimensions/order (`18/22/23/10`), nhãn `5` lớp & `2` lớp, `state_dict` CPU `float32`, chuẩn checkpoint `.pt` + `.meta.json` (`weights_only=True`), `model_signature` và tương thích giữa các Client. | **COMPLETE_WITH_PENDING_CHOICES** |
| **[fl_contract.md](fl_contract.md)** | Hợp đồng Học liên kết (`v1.0.2-draft-aligned`): luồng `G3/G4`, gói `GlobalWeightsPackage` & `ClientUpdatePackage`, chính sách `weighted_loss_preserve_raw_nk` (cấm SMOTE làm sai `n_k`), kiểm tra tương thích `model_signature`/`state_dict`, `FedAvg` trọng số theo `n_k` thực tế & fallback `S(t)=∅`, khóa `(task_id, round_id, client_id)`, `11` mã lỗi chuẩn `ERR_*`, giao điểm `hash_contract.md v0.2`. | **COMPLETE_WITH_PENDING_CHOICES** |
| **[A1_CROSS_TEAM_ALIGNMENT.md](A1_CROSS_TEAM_ALIGNMENT.md)** | Đối chiếu liên nhóm toàn diện với `A2` (`75f8886`), `A3` (`PR #17`), `B1` (`W03` + `W04 PR #18`), `B2` (`PR #12`), `B3` (`PR #15`), `C1` (`PR #14`), `C2` (`PR #19`), `C3` (`PR #16`) và `C4`; ghi nhận điểm khớp, xung đột (`source_line` `0-based` vs `1-based`, `C2` chỉ hỗ trợ `18f`, `PR #15/#6` cần rebase `main`, `Dockerfile 3.9`) và các mục chờ xác nhận. | **COMPLETE** |
| **[DEMO_CHECKLIST_PHASE2_v1.md](DEMO_CHECKLIST_PHASE2_v1.md)** | Checklist Demo Giai đoạn 2 (`02–03/01/2027`) gồm `23` hạng mục có ID thuộc `7` nhóm (`DC-ENV`, `DC-DATA`, `DC-MOD`, `DC-FL`, `DC-CKPT`, `DC-EVAL`, `DC-BC`), đầy đủ điều kiện `PASS`, bằng chứng, chủ sở hữu và trạng thái thực tế. | **COMPLETE_TRACKER** |
| **[A1_CHANGELOG.md](A1_CHANGELOG.md)** | Nhật ký thay đổi từ Tuần 1 (`V1.3/R4.3`) → Tuần 2 (`V2.2`) → Tuần 3 (`V1.1 FINAL`) → Tuần 4 (`P2-W4-A1 v1.0`). | **COMPLETE** |
| **[README.md](README.md)** | Tài liệu điều hướng chính và tổng hợp các đầu mối cần Mentor / C2 / B3 / B2 / C4 xác nhận trước cổng `09/12`–`13/12`. | **COMPLETE** |

---

## 2. Các Quyết định Mở Cần Xác nhận Trước Khi Khóa Hoàn Toàn

### 2.1. Cần Mentor Phê duyệt (`PENDING_MENTOR` — Phiên chốt Giai đoạn 1 → Giai đoạn 2)
1. **`D-01`:** Chốt sử dụng `HCRL Car-Hacking` hay kích hoạt phương án dự phòng `can-train-and-test` (`CC BY 4.0`).
2. **`D-02`:** Chốt lộ trình kiến trúc IDS (`MLP` baseline ở Tuần 4–5 → `1D-CNN` / `Hybrid CNN-BiLSTM` ở Tuần 6).
3. **`DEC-002`:** Chốt chính sách loại đoạn đuôi lặp `891.068 × 4` dòng (`exclude` khuyến nghị dựa trên `B1 K2`).
4. **`DEC-003`:** Chốt bài toán nhãn chính (**Đa lớp `5` lớp** vs **Nhị phân `2` lớp**).
5. **`DEC-004` & `DEC-008`:** Chốt `Purged Temporal Split` (`70/15/15`, `1%`) và phân hoạch FL `Train-only` (`K = 3..5`, `Dirichlet α = 0.5`).
6. **`DEC-005`:** Chốt 1 bộ token `label_provenance` (`observed_flag`/`inferred_from_source` vs `observed`/`inferred`).
7. **`DEC-007` & `DEC-009`:** Chốt hồ sơ đặc trưng chính (`hcrl_frame_18` `18f`, `b2_baseline_a_23` `23f`, hoặc `b2_baseline_b_22` `22f`), chiến lược scaling FL Non-IID và độ dài cửa sổ chuỗi `L`.
8. **`D-05` & `D-06`:** Chốt giao thức `Flower gRPC` vs `REST` (`D-05`) và hướng bộ lọc Lớp 2 `Krum`/`Median` cho Giai đoạn 3 (`D-06`).

### 2.2. Cần Các Nhóm Kỹ thuật Xác nhận & Xử lý (`PENDING_C2_B3` / `PENDING_B2_C4`)
1. **`B1` + `C1` + `C2` + `B3` (`CONFLICT_DETECTED`):** Chuẩn hóa thống nhất chỉ số `source_line` (**`0-based`** trong `B1 W04` / `B2` vs **`1-based`** trong `C1 w3_c1.py` / `C2 W3Dataset`) trước khi nối `partition_map.json` vào DataLoader.
2. **`C1` + `C2` (`PENDING_C2_B3`):** Nếu Mentor chọn `23f` hoặc `22f` ở `DEC-007`, mở rộng `w3_c1.py` và `W3Dataset` (hiện mới khóa `hcrl_frame_18`); xuất lát cắt/toàn tập HCRL để `A2` chạy đóng `2 SKIP` cuối cùng.
3. **`B3` + `C2` + `A2` (`PENDING_C2_B3`):** Chốt xử lý `BatchNorm` buffers trong `FedAvg`, ngưỡng `round_timeout_s`, và kiểm chứng giao thức `ndarrays` của `flwr` khớp thứ tự `state_dict_keys`.
4. **`B2` (`IR-06`, `BLK-001`):** Đồng bộ `docs/preprocessing/feature_extraction_spec_v1.md` với quy tắc `within_dlc_missing = reject` và xác nhận thay đổi trên `C3 PR #16`.
5. **`C3` + `A2` + `A1` (`P2-W4-C3`):** Khóa đặc tả byte `sgod-torch-bin-v1` khớp `docs/blockchain/hash_contract.md` (`Draft v0.2`) và xử lý `run_b2_validation.py` dòng `63, 66`.
6. **`C4` + `A4`:** `A4` đẩy gói `V1.1` lên GitHub; `B3` rebase `PR #15` theo `main`; `C4` merge đủ các PR Tuần 3–4, nâng `Dockerfile` từ `python:3.9-slim` lên `3.11+`, chốt `requirements.txt` (`torch`, `flwr`) và chạy `smoke_test.py`.

---

## 3. Lưu ý Tích hợp vào Kho `Toann06/SGOD-Group6-IDS`
- Khi đưa các tệp này vào kho Git chung `SGOD-Group6-IDS`, theo quy ước của `A1-W3-02` và `A2/B2`, có thể đặt hai tệp hợp đồng (`model_interface.md`, `fl_contract.md`) tại `docs/` và toàn bộ bộ hồ sơ `A1` Tuần 4 tại `reports/a1/week04/` (không ghi đè `reports/a1/week03/`).
- Tài liệu gốc tại `SGOD_Tuan_1/`, `SGOD_Tuan_2/`, `SGOD tuần 3/` và `A2_IDS_INPUT_SPEC/` được bảo toàn nguyên vẹn.
