# A1 HANDOVER MANIFEST — SGOD TUẦN 4 (`SGOD-P2-W4-A1 · v1.0.2`)

## 1. Thông tin Phát hành & Trạng thái Bàn giao

| Thuộc tính | Giá trị chính thức |
|---|---|
| **Mã nhiệm vụ & Phiên bản** | `SGOD-P2-W4-A1` · `v1.0.2` *(bản hoàn thiện sau `A1_FINAL_AUDIT.md` & rà soát độc lập `AUD-09` cùng A2, `05/12/2026`)* |
| **Gói bàn giao ZIP** | `SGOD_A1_W04_Handover_v1.0.2.zip` *(thư mục giải nén: `SGOD_A1_W04_Handover_v1.0.2/`)* |
| **Tệp checksum gói ZIP** | `SGOD_A1_W04_Handover_v1.0.2.zip.sha256` + `SHA256SUMS.txt` bên trong gói |
| **Chủ sở hữu & Reviewer** | **Owner:** `A1` (Trúc Ngân — Kiến trúc & Đồng bộ tích hợp) · **Reviewer dự kiến:** `A2/A3` (Technical), Mentor / Chủ trì các nhóm |
| **Deadline ClickUp** | `13/12/2026` *(cổng rà soát nội bộ `09/12` & `11/12/2026`)* |
| **Trạng thái bàn giao chính thức** | **`READY_FOR_REVIEW_WITH_OPEN_CONFLICTS_AND_PENDING_DECISIONS`** |

---

## 2. Danh mục Tệp Bàn giao, Dung lượng & SHA-256 Checksum

> [!NOTE]
> Toàn bộ 7 tệp cốt lõi đã được kiểm định tại [A1_FINAL_AUDIT.md](A1_FINAL_AUDIT.md) (`0` lỗi nội tại chưa xử lý, `0` liên kết gãy, `0` rò rỉ đường dẫn cá nhân, `0` LaTeX thô) và giữ nguyên từng byte trong gói bàn giao.

| STT | Tên tệp | Vai trò | Kích thước (bytes) | SHA-256 Checksum |
|---:|---|---|---:|---|
| 1 | [README.md](README.md) | Tài liệu điều hướng chính & tổng hợp đầu mối mở | `6.821` | `81e044094108452cfce88b5405cb37d5ab9a4c26199a78172c0114e68f440141` |
| 2 | [model_interface.md](model_interface.md) | Đặc tả giao diện mô hình IDS, tensor `(B,F)/(B,L,F)`, `4` profile, nhãn, `state_dict`, checkpoint `.pt` & `model_signature` | `22.494` | `2853b329a48fbaa5ff5c2d59c928e2d212d85b365bc312ca9231fd0caec215c6` |
| 3 | [fl_contract.md](fl_contract.md) | Hợp đồng FL Server ↔ Client (`G3/G4`), `weighted_loss_preserve_raw_nk`, `FedAvg`, `round_id`/`client_id`/`model_version`, ánh xạ `C3 hash_contract.md v0.2` & `11` mã lỗi | `19.167` | `f217483b21810d8e6da3411dd8cec8792f8de446b0c58eabd12bd2bf9c3b4c0f` |
| 4 | [A1_CROSS_TEAM_ALIGNMENT.md](A1_CROSS_TEAM_ALIGNMENT.md) | Đối chiếu liên nhóm thực chứng với `A2`, `A3`, `B1`, `B2`, `B3`, `C1`, `C2`, `C3`, `C4` | `12.805` | `b695f6abb622eb565106ea51093dbd096557203137c871b828d0bee3e99094a9` |
| 5 | [DEMO_CHECKLIST_PHASE2_v1.md](DEMO_CHECKLIST_PHASE2_v1.md) | Checklist Demo Giai đoạn 2 (`23` hạng mục thuộc `7` nhóm `DC-ENV`..`DC-BC`) | `12.322` | `9f74236efdba0a60ee8ca9110213d60dc1e53bfb3d9068935adb1d4445bc23b1` |
| 6 | [A1_CHANGELOG.md](A1_CHANGELOG.md) | Lịch sử thay đổi Tuần 1 → Tuần 4 (`v1.0.2`) | `7.951` | `7c982293c2848dba586043fd24eea77ee087f6ede18b391ceb32da29ca76a0f5` |
| 7 | [A1_FINAL_AUDIT.md](A1_FINAL_AUDIT.md) | Biên bản Final Audit độc lập đối chiếu trực tiếp mã nguồn liên nhóm (`VERIFIED_DIRECTLY` vs `REPORTED_BY_OTHER_TEAM`, gồm `AUD-09`) | `13.853` | `712438fe5fe4ca3a23a6d53fb38d93f2da1798f663402dc869ac22e050fbd247` |
| 8 | `A1_HANDOVER_MANIFEST.md` | Tệp manifest phát hành này *(checksum nội bộ ghi tại `SHA256SUMS.txt`)* | — | *(xem `SHA256SUMS.txt`)* |
| 9 | `SHA256SUMS.txt` | Bảng tổng hợp `SHA-256` chuẩn `/` cho toàn bộ 8 tệp trong gói | — | *(xem gói ZIP)* |

---

## 3. Phạm vi Xác minh & Các Hạng mục Còn `PENDING` / `CONFLICT`

- **Phạm vi thực tế đã xác minh:** Hồ sơ `SGOD-P2-W4-A1` là tài liệu kiến trúc, đặc tả hợp đồng giao diện và đối chiếu liên nhóm ở cấp độ thiết kế/mã nguồn. **Chưa có thử nghiệm huấn luyện mô hình IDS (`MLP`/`1D-CNN`/`LSTM`) trên dữ liệu HCRL thật hay chạy phiên FL Server–Client thực tế nào được ghi nhận hoàn thành** trong gói bàn giao này (toàn bộ hạng mục thực nghiệm trong [DEMO_CHECKLIST_PHASE2_v1.md](DEMO_CHECKLIST_PHASE2_v1.md) giữ nguyên trạng thái `NOT_STARTED` / `IN_PROGRESS` / `BLOCKED`).
- **Các quyết định mở (`PENDING_MENTOR`):** `D-01`, `D-02`, `D-05`, `D-06`, `DEC-002..DEC-009` (kiến trúc mô hình chính, hồ sơ `18f`/`23f`/`22f`, chiến lược scaling FL Non-IID, bài toán `5` lớp vs `2` lớp, `K`, `L`, `label_provenance`).
- **Các xung đột / tồn đọng liên nhóm giữ nguyên trạng thái mở chờ xử lý:**
  1. Lệch chỉ số `source_line`: `0-based` (`B1 W04` / `B2`) vs `1-based` (`C1` / `C2 W3Dataset`) (`PENDING_C2_B3` & `B1/C1`).
  2. Lệch cấu hình `A3 experiment_config.json` (`payload_changed_bytes` thay cho `global_iat` ở `23f`/`22f`) so với `A2`/`B2` (`PENDING_A3`).
  3. `C1`/`C2` mới hỗ trợ `hcrl_frame_18` (`18f`) và chưa xuất bản full HCRL đóng `2 SKIP` ở `A2` (`PENDING_C2_B3`).
  4. Xử lý `BatchNorm` buffers trong `FedAvg` (`PENDING_C2_B3`), chuẩn byte `sgod-torch-bin-v1` (`PENDING_C3_A2_A1`), văn bản `IR-06` & `BLK-001` (`PENDING_B2`), `PR #15` (`B3`) & `PR #6` (`C4`) tách nhánh cũ cần rebase (`0` tệp bị xóa trên `main` theo 3-dot diff), `Dockerfile` dùng `python:3.9-slim`, và gói `A4 V1.1` chưa đẩy lên GitHub.
