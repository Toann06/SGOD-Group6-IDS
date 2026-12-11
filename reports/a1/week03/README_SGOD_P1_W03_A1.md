# HỒ SƠ NHIỆM VỤ A1 – GIAI ĐOẠN 1, TUẦN 3 (`SGOD-P1-W03-A1` · PHIÊN BẢN `V1.1 FINAL`)

- **Đề tài:** Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`)
- **Đơn vị & Nhóm:** Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6
- **Người thực hiện:** Vị trí A1 – Trương Trọng Tấn *(Trưởng Nhóm A – Yêu cầu, Kiến trúc hệ thống & Review tích hợp)*
- **Giai đoạn & Tuần:** Giai đoạn 1 – Tuần 3 (`30/11–06/12/2026`, mốc rà soát khóa `04/12/2026`, hạn nộp `06/12/2026`)
- **Nhiệm vụ A1 Tuần 3:** *Review tài liệu tổng quan và thiết kế đầu vào cho IDS; chốt backlog Giai đoạn 2*
- **Trạng thái hồ sơ:** **Đã xác minh** (`V1.1 FINAL` — đã chấm kiểm chứng trực tiếp trên 8 gói `SGOD_Tuan_3` và kho GitHub `Toann06/SGOD-Group6-IDS`, tổng hợp 8 quyết định trình Mentor ngày `06/12/2026` và chốt `CARRY-OVER-P1` đầu Tuần 4)

## Danh mục sản phẩm (`SGOD_P1_W03_A1`)

### 1. `01_PHASE2_ROADMAP_DIAGRAM/` — Sơ đồ Lộ trình và Điểm bàn giao Giai đoạn 2 (`V1.1`)
- [SGOD_Phase2_Roadmap_And_Dependencies_V1.1.png](01_PHASE2_ROADMAP_DIAGRAM/SGOD_Phase2_Roadmap_And_Dependencies_V1.1.png) (`2581×1730 px`), [SVG](01_PHASE2_ROADMAP_DIAGRAM/SGOD_Phase2_Roadmap_And_Dependencies_V1.1.svg), [PUML](01_PHASE2_ROADMAP_DIAGRAM/SGOD_Phase2_Roadmap_And_Dependencies_V1.1.puml): Sơ đồ lộ trình 3 làn (`Nhóm A / B / C`) × 4 tuần (`Tuần 4–7`, `07/12/2026 – 03/01/2027`) gắn 6 cổng bàn giao cứng (`09/12`, `11/12`, `17/12`, `19/12`, `24–26/12`, `02–03/01`) và điều kiện `CARRY-OVER-P1`.

### 2. `02_OVERVIEW_AND_IDS_INPUT_REVIEW/` — Báo cáo Review Tổng quan Giai đoạn 1 & Thiết kế Đầu vào IDS (`A1-W3-01 V1.1 FINAL`)
- [A1-W3-01_Phase1_Overview_and_IDS_Input_Review.pdf](02_OVERVIEW_AND_IDS_INPUT_REVIEW/A1-W3-01_Phase1_Overview_and_IDS_Input_Review.pdf) (`10` trang, bản nộp chính thức)
- [A1-W3-01_Phase1_Overview_and_IDS_Input_Review.docx](02_OVERVIEW_AND_IDS_INPUT_REVIEW/A1-W3-01_Phase1_Overview_and_IDS_Input_Review.docx) (bản Word chỉnh sửa)
- [A1-W3-01_Phase1_Overview_and_IDS_Input_Review.md](02_OVERVIEW_AND_IDS_INPUT_REVIEW/A1-W3-01_Phase1_Overview_and_IDS_Input_Review.md) (mã nguồn Markdown)
- **Nội dung chốt:** Đánh giá 4 tiêu chí `GĐ1-01..04`, 8 mục `RV-01..08`, 10 tiêu chí đầu vào IDS `INP-01..10`, truy vết đóng 10 lỗi Tuần 2 (`IR-01..10`), ảnh chụp tiến độ toàn bộ 11 vị trí trên GitHub (`A2 75f8886` `310 passed`, `A3 V1.1 / PR #17` `41/41`, `A4 V1.1` `12/12`, `B1` `6/6` + `K2`, `B2` `166/166`, `B3 PR #15` `3/3`, `C1 PR #14`, `C3 PR #16` `31/31` + `6/6` SHA-256) và danh mục 8 quyết định trình Mentor `06/12/2026`.

### 3. `03_PHASE2_BACKLOG_AND_PLAN/` — Kế hoạch & Backlog Giai đoạn 2 (`A1-W3-02 V1.1 FINAL`)
- [A1-W3-02_Phase2_Backlog_and_Integration_Plan.pdf](03_PHASE2_BACKLOG_AND_PLAN/A1-W3-02_Phase2_Backlog_and_Integration_Plan.pdf) (`10` trang, bản nộp chính thức)
- [A1-W3-02_Phase2_Backlog_and_Integration_Plan.docx](03_PHASE2_BACKLOG_AND_PLAN/A1-W3-02_Phase2_Backlog_and_Integration_Plan.docx) (bản Word chỉnh sửa)
- [A1-W3-02_Phase2_Backlog_and_Integration_Plan.md](03_PHASE2_BACKLOG_AND_PLAN/A1-W3-02_Phase2_Backlog_and_Integration_Plan.md) (mã nguồn Markdown)
- **Nội dung chốt:** Nhúng sơ đồ lộ trình `V1.1`, điều kiện đầu vào & `CARRY-OVER-P1` (`C1 → C2`, `C4`, `B2`), 3 hợp đồng cần khóa (`model_interface.md`, `fl_contract.md`, `sgod-torch-bin-v1`), **44 đầu việc chuẩn ClickUp (`P2-W4-A1` → `P2-W7-C4`)** đồng bộ tiến độ thực tế, ma trận 6 rủi ro (`R2-01..06`) và Checklist Demo Giai đoạn 2 (`02–03/01/2027`).

### 4. Kiểm chứng toàn vẹn gói bàn giao
- [SHA256SUMS.txt](SHA256SUMS.txt): Mã băm `SHA-256` chuẩn `LF` xác minh `100%` toàn bộ tệp trong gói `SGOD_P1_W03_A1`.
