# SGOD · A1 CHANGELOG (`A1_CHANGELOG.md`)

Tài liệu theo dõi lịch sử thay đổi toàn bộ hồ sơ kỹ thuật thuộc vị trí **A1 (Trưởng Nhóm A — Yêu cầu, Kiến trúc & Đồng bộ tích hợp)** xuyên suốt từ Tuần 1 đến Tuần 4 (`P2-W4-A1`). Mọi phiên bản lịch sử được bảo toàn nguyên trạng.

---

## [P2-W4-A1 · v1.0.2] — 2026-12-05 (Vá rà soát độc lập cùng A2)
- Cập nhật `3` điểm tinh chỉnh sau đối chiếu độc lập với mã nguồn live trên GitHub và `A2`:
  1. `fl_contract.md` §4.1: Bổ sung quy tắc mất cân bằng lớp `weighted_loss_preserve_raw_nk` (dùng `CrossEntropyLoss(weight=...)` theo nghịch đảo tần suất, cấm SMOTE/resampling làm sai lệch `n_k` thực tế gửi cho `FedAvg`).
  2. `A1_CROSS_TEAM_ALIGNMENT.md`, `A1_FINAL_AUDIT.md`, `README.md`, `A1_HANDOVER_MANIFEST.md`: Đính chính kết quả kiểm tra `git diff --diff-filter=D origin/main...pr15` và `origin/main...pr6` (3-dot merge-base) đều ghi nhận **`0` tệp bị xóa trên `main`** (giữ khuyến nghị rebase trước khi merge để chạy test đồng bộ).
  3. `fl_contract.md` §5.1/§7, `A1_CROSS_TEAM_ALIGNMENT.md`, `A1_FINAL_AUDIT.md`, `A1_CHANGELOG.md`: Chuyển các công thức LaTeX thô sang ký hiệu Unicode/code sạch và bỏ dấu chấm than trong văn xuôi để tương thích đồng thời cả GitHub Markdown và xuất `.docx`/`.pdf`.

---

## [P2-W4-A1 · v1.0.1] — 2026-12-05 (Vá hậu kiểm `A1_FINAL_AUDIT.md`)
- Sửa 3 điểm sai lệch thực tế phát hiện khi đối chiếu trực tiếp mã nguồn:
  1. `model_interface.md` & `A1_CROSS_TEAM_ALIGNMENT.md`: Sửa danh sách `12` cột `EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS` theo đúng `src/a2_input_spec/feature_config.py` L52–65 (`label`, `extra_field` thay vì `source_id`, `row_index`) và ghi chú giới hạn `(B, C)` `float32` so với `A2 tensor_validation.py`.
  2. `model_interface.md` & `A1_CROSS_TEAM_ALIGNMENT.md`: Đính chính phát hiện xung đột `A3 experiment_config.json` dùng `payload_changed_bytes` thay cho `global_iat` ở `23f`/`22f` (chỉ `18f` và `10f` khớp `100%` giữa `A2` và `A3`); bổ sung cảnh báo `PR #6` (`C4`) có diff xóa tệp cũ trên `main`.
  3. `fl_contract.md`: Bổ sung bảng ánh xạ trường 1–1 sang `C3 docs/blockchain/hash_contract.md Draft v0.2` (`weights_sha256 ↔ weights_hash`, `client_id ↔ participant_id`, `submitted_at_utc ↔ timestamp`, `contract_version="v2"`, `hash_algorithm`, `serialization_version`).
  4. `README.md` & `A1_CHANGELOG.md`: Đính chính số lượng hạng mục `DEMO_CHECKLIST_PHASE2_v1.md` từ `19` thành `23` mục (`DC-ENV-01..04`, `DC-DATA-01..05`, `DC-MOD-01..03`, `DC-FL-01..04`, `DC-CKPT-01..02`, `DC-EVAL-01..03`, `DC-BC-01..02`).

---

## [P2-W4-A1 · v1.0] — 2026-12-05 (Tuần 4 — Giai đoạn 2)
**Phạm vi:** Hợp đồng Giao diện Mô hình, Hợp đồng FL, Đồng bộ Liên nhóm & Checklist Demo Giai đoạn 2 (`07/12 – 13/12/2026`).

### Đã bổ sung (6 tệp hồ sơ tại `SGOD_Tuan_4/A1/`)
- **`model_interface.md` (`v1.0-draft-aligned`):**
  - Chuẩn hóa hợp đồng tensor đầu vào `(B, F)` / `(B, L, F)` `float32`, nhãn `y` `(B,)` `int64`, đầu ra `logits` `(B, C)` `float32` và quy đổi `P(Attack) = 1 - P(normal)`.
  - Định nghĩa giao diện tham số hóa cho 3 profile `Schema 1.0.0` (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`) + `mock_10`, danh sách `12` cột cấm rò rỉ, ánh xạ nhãn `5` lớp và `2` lớp (`class_order`).
  - Quy chuẩn `state_dict` (`OrderedDict` CPU `float32`, `contiguous`), quy chuẩn lưu/nạp an toàn cặp `<name>.pt` + `<name>.meta.json` (`torch.load(..., weights_only=True)`), quy trình `verify_checkpoint()` 6 bước và `model_signature` SHA-256 chống lệch phiên bản giữa các Client.
- **`fl_contract.md` (`v1.0-draft-aligned`):**
  - Đặc tả luồng giao tiếp `G3` (`GlobalWeightsPackage`) & `G4` (`ClientUpdatePackage`) giữa `C2 FL Server` và `B3 FL Client`.
  - Chuẩn hóa thuật toán `FedAvg` theo `n_k` thực tế (`float64` accumulation → `float32`), fallback an toàn khi `S(t) = ∅` (`round_failed = True`, giữ nguyên `W_{t-1}`), tiêu chí chọn `best checkpoint` (`max macro_f1`, tie-break `min val_loss`), tách `3` tầng độ trễ, quy tắc khóa `(task_id, round_id, client_id)` và `11` mã lỗi chuẩn (`ERR_*`).
- **`A1_CROSS_TEAM_ALIGNMENT.md` (`v1.0`):**
  - Đối chiếu chéo trực tiếp với mã nguồn/báo cáo Tuần 3–4 của `A2` (`75f8886`), `A3` (`PR #17`), `B1` (`PR #5` + `W04 PR #18`), `B2` (`PR #12`), `B3` (`PR #15`), `C1` (`PR #14`), `C2` (`PR #19`), `C3` (`PR #13` & `PR #16`) và `C4`.
  - Phát hiện & ghi nhận xung đột index `source_line` **`0-based` (`B1 W04` / `B2`) vs `1-based` (`C1` / `C2 W3Dataset`)**, giới hạn `C2 W3Dataset` hiện mới hỗ trợ `hcrl_frame_18`, `PR #15` cần rebase `main`, `Dockerfile` dùng `python:3.9-slim`, và thiếu `A4 V1.1` trên GitHub.
- **`DEMO_CHECKLIST_PHASE2_v1.md` (`v1.0`):**
  - Chi tiết hóa `DM2-01..DM2-04` thành `23` hạng mục kiểm định có ID (`DC-ENV`, `DC-DATA`, `DC-MOD`, `DC-FL`, `DC-CKPT`, `DC-EVAL`, `DC-BC`), điều kiện `PASS` định lượng, bằng chứng, chủ sở hữu và trạng thái trung thực.
- **`README.md` & `A1_CHANGELOG.md`:** Bộ điều hướng và nhật ký thay đổi thống nhất, sẵn sàng đưa lên ClickUp trước `13/12/2026`.

### Quyết định giữ nguyên trạng thái `PENDING` (KHÔNG tự ý chốt)
- **`PENDING_MENTOR`:** `D-01` (Pháp lý HCRL vs `can-train-and-test`), `D-02` (Kiến trúc chính `MLP` vs `1D-CNN` vs `Hybrid CNN-BiLSTM`), `D-05` (`Flower gRPC` vs `REST`), `D-06` (`Krum`/`Median` GĐ3), `DEC-002` (`exclude` shared tail), `DEC-003` (Multiclass `5` lớp vs Binary), `DEC-004` (`K = 3..5`, `Dirichlet α`), `DEC-005` (`label_provenance` token), `DEC-007` (profile chính `18f/23f/22f` & FL scaling), `DEC-008` (split boundaries), `DEC-009` (sequence length `L`).
- **`PENDING_C2_B3` / `PENDING_B2_C4`:** Khớp offset `source_line` `0-based`/`1-based`, hỗ trợ `23f/22f` trong `C1/C2` nếu `DEC-007` chọn, xử lý `BatchNorm` buffers trong `FedAvg`, hoàn thiện `sgod-torch-bin-v1` (`C3`), đồng bộ văn bản `IR-06` (`B2`), đóng `run_b2_validation.py` (`C3`), hợp nhất các PR vào `main` và nâng Python Docker (`C4`).

---

## [P1-W03-A1 · V1.1 FINAL] — 2026-12-04 (Tuần 3 — Giai đoạn 1)
*(Bảo toàn từ `SGOD tuần 3/WEEK3_DELIVERABLES/GROUP_A/A1_W03_branch_P1-W3-A1-review-and-phase2-backlog/`, commit `136ed26`)*
- Phát hành `A1-W3-01_Phase1_Overview_and_IDS_Input_Review` (`V1.1 FINAL`), `A1-W3-02_Phase2_Backlog_and_Integration_Plan` (`V1.1 FINAL`), sơ đồ lộ trình `SGOD_Phase2_Roadmap_And_Dependencies_V1.1.{png,svg,puml}` và `SHA256SUMS.txt`.
- Kiểm chứng chéo 8 gói bàn giao Tuần 3 (`A2`..`C3`), truy vết `IR-01..IR-10`, tổng hợp `8` quyết định trình Mentor `06/12/2026` và lập backlog `44` đầu việc Giai đoạn 2 (`P2-W4-A1` → `P2-W7-C4`).

---

## [P1-W02-A1 · V2.2] — 2026-11-29 (Tuần 2 — Giai đoạn 1)
*(Bảo toàn từ `SGOD_Tuan_2/SGOD_Tuan_2/A1/`)*
- Phát hành kiến trúc 3 tầng `V2` (`SGOD_Architecture_V2.{pdf,svg,puml}`), thuyết minh `V2.2`, bảng rà giao diện `G1–G6`, luồng `DF-01..06`, `WF-01..08`, ranh giới tin cậy `TB-1..3` và phát hiện `10` vấn đề tích hợp (`IR-01..10`).

---

## [P1-W01-A1 · V1.3 / R4.3 / V1.4] — 2026-11-23 (Tuần 1 — Giai đoạn 1)
*(Bảo toàn từ `SGOD_Tuan_1/SGOD_Tuan_1/A1/`)*
- Ban hành `A1-01 Project Scope V1.3`, `A1-02 Use Case Specification R4.3` (`UC-01..UC-11`), `REQ-01 Verifiable Requirement Specification V1.3` (`AC-01..AC-08`) và sơ đồ kiến trúc `V1.4 Clarified`.
