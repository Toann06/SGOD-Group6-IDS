# SGOD-P1-W03-A1 · KẾ HOẠCH VÀ BACKLOG GIAI ĐOẠN 2: XÂY DỰNG IDS VÀ HỌC LIÊN KẾT (A1-W3-02)

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Tên đề tài chính thức** | Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán *(tên gọi nội bộ: SGOD FL-BC-IDS)* |
| **Đơn vị & Nhóm thực hiện** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6 |
| **Mã nhiệm vụ & Giai đoạn** | `SGOD-P1-W03-A1` · Giai đoạn 1 – Tuần 3 (`30/11/2026 – 06/12/2026`, mốc khóa kế hoạch `04/12/2026`) |
| **Phạm vi kế hoạch Giai đoạn 2** | **Tuần 4 → Tuần 7 (`07/12/2026 – 03/01/2027`)** — Huấn luyện IDS (`MLP → 1D-CNN / LSTM`), Học liên kết `Flower FL` (`CFG-0` và `CFG-A`), đối chứng `IID / Non-IID` và chuẩn bị hợp đồng trọng số cho Blockchain Giai đoạn 3 |
| **Tác giả** | **Trương Trọng Tấn** *(Trưởng Nhóm A – Phụ trách vị trí A1: Yêu cầu, Kiến trúc hệ thống & Kế hoạch tích hợp)* |

---

## Tóm tắt Điều hành

Tài liệu **`A1-W3-02` phiên bản `V1.1 FINAL`** (`04/12/2026`) chốt toàn bộ kế hoạch triển khai và **44 đầu việc chuẩn ClickUp (`P2-W4-A1` → `P2-W7-C4`)** cho `11` vị trí trong **Giai đoạn 2 (`07/12/2026 – 03/01/2027`)** — hiện thực hóa kiến trúc phát hiện xâm nhập mạng CAN bằng Học liên kết [1], [5] trên bộ `HCRL Car-Hacking` [6] và chuẩn bị hợp đồng trọng số cho lớp kiểm chứng Blockchain & phòng thủ đầu độc ở Giai đoạn 3 [2]–[4], [8] — đã đồng bộ hoàn chỉnh với kết quả kiểm chứng thực tế cuối Tuần 3 (`A1-W3-01 V1.1 FINAL`):

1. **Tận dụng trực tiếp các nền tảng đã hoàn thành sớm ở Tuần 3:** Khung đánh giá `Phase2Evaluator`, `MetricsLogger`, `purged_temporal_split()` kèm cảnh báo `K2_WARNING`, cổng `checkpoint_frozen=True` và kiểm định đối chứng công bằng `are_runs_comparable()` của `A3 V1.1` (`PR #17`, `41/41` Đạt) cùng gói đầu vào không xung đột `src/a2_input_spec/` của `A2` (`commit 75f8886`, `310 passed`) đã sẵn sàng — giúp Tuần 4 tập trung thẳng vào **khóa hợp đồng mô hình, huấn luyện `MLP Baseline` và nối dữ liệu HCRL thật**.
2. **Đóng dứt điểm các hạng mục chuyển tiếp (`CARRY-OVER-P1`) trong `48` giờ đầu Tuần 4 (`07–08/12`):** Phân giao rõ cho `C1 → C2` (xuất chuỗi HCRL liên tục sạch `13,99` triệu dòng đóng `2 SKIP` ở `A2`), `C4` (gộp toàn bộ PR cuối vào `main`, khóa `Python` chuẩn và chạy xanh `smoke_test.py`) và `B2` (đồng bộ tài liệu `IR-06`) trước cổng bàn giao **`09/12/2026`**.
3. **Kiểm soát chặt tiến độ qua `6` cổng bàn giao cứng (*Hard Gates*) và `6` rủi ro chuyển tiếp (`R2-01..06`):** Bảo đảm toàn bộ cấu hình đối chứng (`CFG-0` tập trung so với `CFG-A` Học liên kết `IID / Non-IID`; `Baseline-A 23f` so với `Baseline-B 22f` loại bỏ `CAN ID`) chạy trên cùng tập Kiểm thử khóa cứng, hướng tới **Feature Freeze (`31/12/2026`)** và **Demo Nghiệm thu Giai đoạn 2 (`02–03/01/2027`)**.

---

## Chương 1. Lộ trình, Điều kiện Đầu vào và Ba Hợp đồng Cốt lõi Giai đoạn 2

### 1.1. Sơ đồ Lộ trình và 6 Cổng bàn giao Giai đoạn 2 (`Tuần 4 – Tuần 7`)

![Hình 1.1: Sơ đồ Lộ trình và 6 cổng bàn giao liên nhóm Giai đoạn 2 V1.1 (Tuần 4–7, 07/12/2026 – 03/01/2027)](../01_PHASE2_ROADMAP_DIAGRAM/SGOD_Phase2_Roadmap_And_Dependencies_V1.1.png)

*Hình 1.1: Sơ đồ lộ trình ba làn chức năng song song (Nhóm A, Nhóm B, Nhóm C) qua bốn tuần Giai đoạn 2 kèm sáu cổng bàn giao cứng (`09/12`, `11/12`, `17/12`, `19/12`, `24–26/12`, `02–03/01`). Mã nguồn vector lưu tại `01_PHASE2_ROADMAP_DIAGRAM/SGOD_Phase2_Roadmap_And_Dependencies_V1.1.{puml, svg, png}`.*

- **Ba làn chức năng song song:** Nhóm A (`A1–A4`: kiến trúc, mô hình IDS `MLP → 1D-CNN/LSTM`, đánh giá đa hạt giống và phân tích biên), Nhóm B (`B1–B3`: phân vùng `Train-only` `IID / Non-IID` và `Flower Client`), Nhóm C (`C1–C4`: đường ống nạp dữ liệu, `FL Server FedAvg`, chuẩn tuần tự hóa nhị phân `sgod-torch-bin-v1` và đóng gói Docker/QA).
- **Nguyên tắc dịch chuyển qua 4 tuần:** Khóa hợp đồng và đóng tồn đọng Giai đoạn 1 (`Tuần 4`) → huấn luyện dữ liệu thật và chạy vòng FL đầu tiên (`Tuần 5`) → mở rộng `1D-CNN/LSTM` và benchmark `IID` so với `Non-IID` (`Tuần 6`) → đóng băng tính năng và Demo Nghiệm thu (`Tuần 7`).

### 1.2. Điều kiện đầu vào (`06/12/2026`) và các hạng mục chuyển tiếp (`CARRY-OVER-P1`)

- **Điều kiện đầu vào từ phiên nghiệm thu `06/12/2026`:** Giảng viên hướng dẫn phê duyệt `8` quyết định mở tổng hợp tại `A1-W3-01 V1.1` (`D-01`, `D-02`, `DEC-002..008`, `D-06`) và hoàn tất gộp các nhánh sạch (`PR #15` của B3, `PR #16` của C3, `PR #17` của A3, PR của A2 và A4) vào nhánh `main`.
- **Hạng mục chuyển tiếp bắt buộc đóng trước `09/12/2026` (`CARRY-OVER-P1`):**
  1. `C1 → C2`: xuất lát cắt/toàn tập HCRL liên tục sạch (`13.994.074` dòng sau chính sách `exclude`) và chạy đóng `2` mục bỏ qua (`SKIP`) cuối cùng trong kiểm định tensor của `A2` (`IR-03`, `IR-07`).
  2. `C4`: khóa phiên bản `Python` chuẩn (`3.11` hoặc `3.12`), đồng bộ `requirements.txt` sau gộp nhánh và chạy xanh `smoke_test.py` toàn kho (`IR-10`).
  3. `B2`: cập nhật đồng bộ tài liệu `feature_extraction_spec_v1.md` với quy tắc `within_dlc_missing = reject` và đối chiếu `SCHEMA_COLS` `16` trường so với `15` cột (`IR-06`).

### 1.3. Ba hợp đồng kỹ thuật bắt buộc khóa sớm trong Giai đoạn 2

1. **`model_interface.md` (khóa `09/12`, chủ trì `A2`, `A1` duyệt):** Khóa hình dạng đầu vào `(B, F)` kiểu `float32`, đầu ra logits/xác suất chuẩn hóa đúng thứ tự `class_order`, giao diện `fit/evaluate`, quy ước tên tensor trong `PyTorch state_dict` và cấu trúc lưu checkpoint `.pt` kèm `metadata.json`.
2. **`fl_contract.md` (khóa `09–11/12`, chủ trì `C2`, phối hợp `B3` và `A3`):** Khóa giao thức truyền `D-05` (`gRPC` mặc định của Flower hoặc `REST`), cấu trúc tham số trao đổi `W_k` kèm số mẫu huấn luyện thực tế `n_k`, cơ chế loại bỏ bản cập nhật chứa `NaN/Inf` và giữ nguyên trọng số toàn cục `W_t` nếu vòng học không có bản cập nhật hợp lệ.
3. **Chuẩn tuần tự hóa nhị phân `sgod-torch-bin-v1` (khóa `13/12`, kiểm chứng lại `27/12`, chủ trì `C3`):** Phối hợp cùng `docs/blockchain/hash_contract.md` (`Draft v0.2`) viết bộ kiểm thử đơn vị bảo đảm tuần tự hóa và giải tuần tự hóa xác định bit-level `100%` trên mọi mô hình trước khi nối Smart Contract ở Giai đoạn 3.

---

## Chương 2. Backlog Chi tiết Giai đoạn 2 (44 Đầu việc Chuẩn ClickUp)

### 2.1. Tuần 4 (`07/12 – 13/12/2026` · Hạn chót `13/12`) — Đóng Chuyển tiếp, Khóa Hợp đồng và Prototype

**Cổng nội tuần:** `09/12` (`A → B, C`: chốt `model_interface` và đóng `CARRY-OVER-P1`) · `11/12` (`B ↔ C`: Client–Server trao đổi thử).  
**Tiêu chí Hoàn thành Tuần 4:** Đóng toàn bộ `CARRY-OVER-P1`; `MLP Baseline` chạy tối thiểu `1` epoch; nguyên mẫu Flower Client–Server trao đổi thông; hoàn tất phân hoạch `Train-only` cho các nút khách (`0%` rò rỉ tập Kiểm thử).

| Mã Task | Vị trí | Nhiệm vụ chi tiết | Phụ thuộc đầu vào | Đầu ra và Tiêu chí Hoàn thành (DoD) | Hạn |
|---|---|---|---|---|---|
| `P2-W4-A1` | **A1** | Phê duyệt nội bộ `model_interface.md` khớp `fl_contract.md`, khóa chiều đặc trưng theo `DEC-007` (`18/23/22`), kiểm chứng đóng `CARRY-OVER-P1` và phát hành Checklist Demo Giai đoạn 2. | `A1-W3-01 V1.1`, `A2`, `C2` | Hợp đồng đã ký duyệt nội bộ; xác nhận đóng `IR-03/06/07/10`; Checklist Demo v1. | `09/12` |
| `P2-W4-A2` | **A2** | Chạy đóng `2 SKIP` sanity check trên chuỗi HCRL thật từ `C2`; cài đặt và huấn luyện thử `MLP Baseline` tối thiểu `1` epoch, xuất mẫu `state_dict` chuẩn `model_interface.md`. | `GĐ1-03`, `C1`, `C2` | Sanity check `0 FAIL / 0 SKIP`; script train MLP chạy tối thiểu `1` epoch kèm checkpoint mẫu. | `11/12` |
| `P2-W4-A3` | **A3** | Khóa `experiment_config.json` bản `v1.0-locked` theo quyết định Mentor `06/12`; nối khung `Phase2Evaluator` (`V1.1`, `41/41` Đạt) trực tiếp vào đầu ra dự đoán thật của `A2` và mở khóa kiểm chứng `origin = "REAL"`. | `A3 V1.1` (`PR #17`), `P2-W4-A2` | Bản cấu hình khóa `v1.0-locked`; chạy thành công `Phase2Evaluator` trên đầu ra `A2`, xuất JSON/CSV thật. | `12/12` |
| `P2-W4-A4` | **A4** | Mở rộng bộ kiểm thử biên trên đầu vào mô hình (`NaN/Inf`, giá trị ngoài miền, `DLC` biên, sai thứ tự cột) và đánh giá sơ bộ độ tin cậy dự đoán của `MLP` nguyên mẫu. | `A4 V1.1`, `P2-W4-A2` | Bộ kiểm thử biên chạy tự động đạt `100%` kèm báo cáo phát hiện bất thường. | `13/12` |
| `P2-W4-B1` | **B1** | Thực hiện chia tập `Train` (sau `Purged Temporal Split` toàn cục `70/15/15` + đệm `1%`) thành `K` phân vùng nút khách FL (`K = 3..5`) theo `IID` và `Non-IID` (`DEC-004`). | `B2 split`, `A3 V1.1` | Tệp `partition_manifest.json` và script tái lập theo 3 hạt giống `[42, 43, 44]`. | `10/12` |
| `P2-W4-B2` | **B2** | Đóng `IR-06` (đồng bộ `feature_extraction_spec_v1.md` và `SCHEMA_COLS`); kiểm định chéo bảo đảm mọi phân vùng Client có `0` trùng lặp `(source_file, source_line)` với Val/Test. | `P2-W4-B1` | Tài liệu `B2` đã đồng bộ; script `verify_partitions.py` Đạt `100%` kèm bảng phân phối lớp từng Client. | `12/12` |
| `P2-W4-B3` | **B3** | Dựng nguyên mẫu `Flower Client` nối `model_interface.md`, thực hiện huấn luyện cục bộ thử và trả cặp `(W_k, n_k)` đúng quy ước bảo toàn số mẫu thực. | `09/12 API`, `P2-W4-B1` | Nguyên mẫu Client chạy `fit/evaluate` cục bộ thành công, kết nối thử với `C2` ngày `11/12`. | `11/12` |
| `P2-W4-C1` | **C1** | Phối hợp `C2` xuất lát cắt/toàn tập HCRL sạch (`13,99` triệu dòng); chuẩn hóa dataloader cung cấp `(X float32, y int64)` cho cả `A2` và `B3` kèm kiểm thử hiệu năng đọc. | `GĐ1-02`, `09/12 API` | Dataloader kiểm thử Đạt trên cả luồng cục bộ `A2` và phân vùng Client `B3`. | `10/12` |
| `P2-W4-C2` | **C2** | Đóng `CARRY-OVER-P1` (`IR-03/07`: gỡ hàm thiếu `dtype=str`, bàn giao chuỗi HCRL liên tục cho `A2` trước `09/12`); dựng nguyên mẫu `FL Server` (Flower/gRPC) nhận `(W_k, n_k)` và tổng hợp `FedAvg`. | `09/12 API`, `P2-W4-C1` | Đóng `IR-03/07`; Server nguyên mẫu trao đổi thông với Client `B3` ngày `11/12`. | `11/12` |
| `P2-W4-C3` | **C3** | Đóng phần tồn đọng nhỏ `IR-02` (cập nhật hoặc đánh dấu ngừng dùng `run_b2_validation.py` dòng `63, 66`); đối khớp `docs/blockchain/hash_contract.md` (`Draft v0.2`) với `sgod-torch-bin-v1` và viết kiểm thử round-trip `SHA-256`. | `P2-W4-A2`, `PR #16` | Đóng hoàn toàn `IR-02`; kiểm thử round-trip Đạt `100%` (khớp bit-level `SHA-256` qua 2 lần chạy độc lập). | `13/12` |
| `P2-W4-C4` | **C4** | Đóng `CARRY-OVER-P1` (`IR-10`: gộp toàn bộ PR cuối vào `main`, khóa `Python` chuẩn & `smoke_test.py` trước `08/12`); dựng `Dockerfile` và `compose.yaml` cho 1 Server + tối thiểu `2` Client. | `P2-W4-B3`, `P2-W4-C2` | Nhánh `main` hợp nhất xanh `100%`; chạy dựng được cụm Server–Client kèm nhật ký lỗi. | `13/12` |

---

### 2.2. Tuần 5 (`14/12 – 20/12/2026` · Hạn chót `20/12`) — Huấn luyện Thật và Vòng FL Đầu Tiên

**Cổng nội tuần:** `17/12` (`A → B`: bàn giao checkpoint/API mô hình chuẩn) · `19/12` (`B + C`: chạy thông tối thiểu `1` vòng FL thật với `2–3` nút khách).  
**Tiêu chí Hoàn thành Tuần 5:** Có bảng kết quả `IDS Metrics v1` trên dữ liệu HCRL thật; `Flower Client` huấn luyện thật; `FedAvg Server` điều phối nhiều nút khách ổn định.

| Mã Task | Vị trí | Nhiệm vụ chi tiết | Phụ thuộc đầu vào | Đầu ra và Tiêu chí Hoàn thành (DoD) | Hạn |
|---|---|---|---|---|---|
| `P2-W5-A1` | **A1** | Chốt phiên bản `model_interface.md v1.0` cho Nhóm B/C; rà soát Pull Request tích hợp giữa `A2 ↔ B3 ↔ C2` bảo đảm không rò rỉ tập Kiểm thử. | `P2-W4-A2`, `P2-W4-C2` | Bản khóa `model_interface.md v1.0` và biên bản review PR tích hợp. | `17/12` |
| `P2-W5-A2` | **A2** | Huấn luyện `MLP Baseline` (`CFG-0`) trên tập HCRL thật qua 3 hạt giống `[42, 43, 44]` cho cả cặp đối chứng `Baseline-A (23f)` và `Baseline-B (22f)` (loại bỏ `CAN ID`). | `P2-W4-A2`, `P2-W4-C1` | Checkpoint `.pt` tốt nhất (`max Macro-F1`, hòa xét `min val_loss`) bàn giao `B3` ngày `17/12`. | `17/12` |
| `P2-W5-A3` | **A3** | Chạy `Phase2Evaluator` trên kết quả `CFG-0` thật (bật `checkpoint_frozen = True` cho tập Kiểm thử và `require_comparable = True`), xuất **`Bảng Metrics v1`** tách rõ `observed` so với `inferred` và `Ablation CAN ID`. | `P2-W5-A2`, `P2-W4-A3` | Báo cáo `metrics_v1_report.md` kèm bảng CSV và `SHA-256` cho cấu hình tập trung `CFG-0`. | `20/12` |
| `P2-W5-A4` | **A4** | Thực hiện kiểm thử độ bền cơ bản (*robustness*: nhiễu biên, lớp hiếm, độ nhạy theo `CAN ID`) và tổng hợp các dạng dự đoán sai nổi bật. | `P2-W5-A2` | Báo cáo độ bền `v1` kèm danh mục điểm yếu cần khắc phục ở Tuần 6. | `20/12` |
| `P2-W5-B1` | **B1** | Lập thống kê chi tiết số mẫu huấn luyện thực tế `n_k` và tỷ lệ 5 lớp trên từng nút khách FL dùng khi huấn luyện thật. | `P2-W4-B1` | Bảng thống kê `client_stats_v1.json` đối chiếu khớp nhật ký vòng học FL. | `18/12` |
| `P2-W5-B2` | **B2** | Hoàn thiện bộ nạp dữ liệu cục bộ trên các phân vùng thật của từng Client, kiểm tra đồng bộ ánh xạ nhãn và thứ tự cột đặc trưng. | `P2-W4-B2`, `P2-W4-C1` | Bộ nạp cục bộ chạy ổn định, `0` rò rỉ trên toàn bộ phân vùng Client. | `17/12` |
| `P2-W5-B3` | **B3** | Nối `Flower Client` với checkpoint/API của `A2`, chạy huấn luyện cục bộ trên dữ liệu thật và truyền `(W_k, n_k)` hợp lệ sang `C2`. | `17/12 API`, `P2-W5-B2` | Client hoàn tất tối thiểu `1` vòng huấn luyện thật và gửi trọng số đạt chuẩn sang `C2`. | `19/12` |
| `P2-W5-C1` | **C1** | Xây dựng bộ kiểm thử xác minh `dtype/shape` đầu vào FL và bảo đảm đường ống đọc an toàn khi nhiều tiến trình Client chạy đồng thời. | `P2-W4-C1`, `P2-W5-B2` | Bộ kiểm thử đầu vào đa tiến trình chạy Đạt `100%`. | `18/12` |
| `P2-W5-C2` | **C2** | Triển khai bộ tổng hợp `FedAvg` [5] (trọng số theo `n_k` thực, lọc `NaN/Inf`, giữ `W_t` nếu vòng rỗng), điều phối tối thiểu `1` vòng FL thật (`CFG-A`) với `2–3` nút khách. | `P2-W4-C2`, `P2-W5-B3` | Chạy thông tối thiểu `1` vòng FL thật (`CFG-A`) ngày `19/12` kèm nhật ký vòng học. | `19/12` |
| `P2-W5-C3` | **C3** | Kiểm tra tuần tự hóa trọng số `sgod-torch-bin-v1` qua nhiều vòng học liên tiếp, đối chiếu mã băm nhất quán giữa phía Client và phía Server. | `P2-W4-C3`, `P2-W5-C2` | Nhật ký đối chiếu `H_local == H_calc` đạt `100%` khớp bit-level qua các vòng FL. | `20/12` |
| `P2-W5-C4` | **C4** | Viết kiểm thử tích hợp (`integration smoke test`) và script khởi chạy tự động `2–3` nút FL, lưu trọn bộ bằng chứng nhật ký thực thi Tuần 5. | `P2-W5-C2` | Script `run_fl_smoke` chạy thành công, lưu đầy đủ nhật ký nghiệm thu Tuần 5. | `20/12` |

---

### 2.3. Tuần 6 (`21/12 – 27/12/2026` · Hạn chót `27/12`) — Mô hình `1D-CNN/LSTM` và Benchmark `IID` so với `Non-IID`

**Cổng nội tuần:** `24/12` (chốt `experiment_config` đầy đủ cho toàn bộ thí nghiệm đối chứng) · `26/12` (chạy hoàn chỉnh so sánh mô hình và `IID` so với `Non-IID`).  
**Tiêu chí Hoàn thành Tuần 6:** Bảng so sánh mô hình chuẩn xác; nhật ký FL đa vòng; `RUNBOOK.md` Docker; bộ đồ thị sơ bộ chuẩn IEEE.

| Mã Task | Vị trí | Nhiệm vụ chi tiết | Phụ thuộc đầu vào | Đầu ra và Tiêu chí Hoàn thành (DoD) | Hạn |
|---|---|---|---|---|---|
| `P2-W6-A1` | **A1** | Rà soát thiết kế thí nghiệm đối chứng (`CFG-0` so với `CFG-A`, `MLP` so với `1D-CNN/LSTM`, `IID` so với `Non-IID`, `23f` so với `22f`) và chốt phạm vi mô hình. | `P2-W5-A3`, `P2-W6-B1` | Biên bản duyệt `experiment_config` khóa ngày `24/12`. | `24/12` |
| `P2-W6-A2` | **A2** | Thử nghiệm `1D-CNN` hoặc `LSTM` trên tensor chuỗi 3D, tinh chỉnh có kiểm soát với cùng ngân sách mẫu, cùng chia tập và cùng 3 hạt giống `[42, 43, 44]`. | `P2-W5-A2`, `24/12 cfg` | Checkpoint và nhật ký huấn luyện `1D-CNN / LSTM` đối sánh trực tiếp với `MLP`. | `26/12` |
| `P2-W6-A3` | **A3** | Chạy `Phase2Evaluator` so sánh `MLP` so với `1D-CNN/LSTM` và `CFG-0` so với `CFG-A` (bắt buộc `strictly_comparable = true`), xuất đồ thị `Macro-F1 / Benign FPR / AP` theo vòng FL. | `P2-W6-A2`, `P2-W6-B3` | Bảng so sánh mô hình đa hạt giống (`mean ± std`) và bộ đồ thị sơ bộ (PNG/CSV). | `27/12` |
| `P2-W6-A4` | **A4** | Phân tích chuyên sâu tỷ lệ báo động giả (`Benign FPR`) và bỏ sót tấn công (`FNR`) theo từng lớp (`dos`, `fuzzy`, `gear`, `rpm`), nhận diện thiên lệch dữ liệu và hiệu ứng Non-IID. | `P2-W6-A3` | Báo cáo phân tích FP/FN và sai lệch theo loại tấn công / kịch bản Non-IID. | `27/12` |
| `P2-W6-B1` | **B1** | Thiết kế tường minh 2 kịch bản Non-IID (*Label-skew* theo `Dirichlet α = 0,5` và *Temporal/source-skew*) kèm đo định lượng mức độ lệch phân bố. | `P2-W5-B1` | Đặc tả và manifest phân vùng `IID`, `Label-skew` và `Time-skew`. | `23/12` |
| `P2-W6-B2` | **B2** | Kiểm tra phân phối lớp trên từng nút khách và phối hợp thực nghiệm đối chứng `IID` so với `Non-IID` bảo đảm tính công bằng dữ liệu. | `P2-W6-B1` | Bảng phân phối lớp từng nút và nhật ký kiểm chứng đối chứng `IID / Non-IID`. | `26/12` |
| `P2-W6-B3` | **B3** | Chạy huấn luyện FL đa vòng (`T ≥ 5..10` vòng) cho cả `IID` và `Non-IID`, xuất đầy đủ chỉ số theo từng nút khách và từng vòng học. | `P2-W5-B3`, `P2-W6-B1` | Bộ nhật ký hoàn chỉnh `round_metrics.csv` và `client_metrics.csv` ngày `26/12`. | `26/12` |
| `P2-W6-C1` | **C1** | Kiểm thử tải nạp dữ liệu khi nhiều Client chạy song song, đo đạc điểm nghẽn I/O và mức tiêu thụ RAM. | `P2-W5-C1`, `P2-W6-B3` | Báo cáo đo tải I/O/RAM và bản vá tối ưu dataloader (nếu phát sinh nghẽn). | `26/12` |
| `P2-W6-C2` | **C2** | Ổn định `FL Server FedAvg`; hoàn thiện nhật ký chi tiết từng vòng học và xử lý an toàn tình huống Client ngắt kết nối hoặc kết nối lại. | `P2-W5-C2` | Server vận hành ổn định đa vòng, không sập khi `1` Client ngắt/nối lại. | `26/12` |
| `P2-W6-C3` | **C3** | Kiểm định `sgod-torch-bin-v1` khi chuyển kiến trúc (`MLP → 1D-CNN/LSTM`), viết kiểm thử bắt chính xác ngoại lệ `VERSION_MISMATCH` và `METADATA_MISMATCH`. | `P2-W6-A2`, `P2-W5-C3` | Bộ kiểm thử bắt đúng `VERSION_MISMATCH` và `METADATA_MISMATCH` Đạt `100%`. | `27/12` |
| `P2-W6-C4` | **C4** | Đóng gói Docker hoàn chỉnh cho Client và Server, biên soạn `RUNBOOK.md`, chạy kiểm thử khởi động, tải và khởi động lại. | `P2-W6-C2` | Bộ Docker Compose dựng toàn hệ FL bằng `1` lệnh kèm `RUNBOOK.md` và nhật ký kiểm thử. | `27/12` |

---

### 2.4. Tuần 7 (`28/12/2026 – 03/01/2027` · Hạn chót `03/01/2027`) — Đóng băng, Tích hợp và Demo Giai đoạn 2

**Cổng nội tuần:** `31/12` (**Feature Freeze Giai đoạn 2**) · `02–03/01/2027` (**Demo và Nghiệm thu Giai đoạn 2**).  
**Tiêu chí Hoàn thành Tuần 7:** IDS cục bộ và FL đa vòng chạy ổn định thực tế; bộ chỉ số và đồ thị hoàn chỉnh; mã nguồn, nhật ký và hợp đồng trọng số đóng băng sẵn sàng bước sang Giai đoạn 3 (Blockchain).

| Mã Task | Vị trí | Nhiệm vụ chi tiết | Phụ thuộc đầu vào | Đầu ra và Tiêu chí Hoàn thành (DoD) | Hạn |
|---|---|---|---|---|---|
| `P2-W7-A1` | **A1** | Biên soạn tài liệu **Kiến trúc IDS/FL thực tế (Giai đoạn 2)**, rà soát tích hợp cuối cùng và điều phối biên bản nghiệm thu Demo Giai đoạn 2. | `P2-W6-A3`, `P2-W7-C2` | Báo cáo Kiến trúc IDS/FL Giai đoạn 2 và Biên bản nghiệm thu Demo (`02–03/01`). | `03/01` |
| `P2-W7-A2` | **A2** | Đóng băng mô hình IDS ổn định nhất, gắn thẻ phiên bản checkpoint và cấu hình tái lập chuẩn. | `P2-W6-A2` | Thẻ `v1.0-phase2` checkpoint và `model_card.md` hoàn tất trước `31/12`. | `31/12` |
| `P2-W7-A3` | **A3** | Tổng hợp báo cáo định lượng cuối Giai đoạn 2 (đủ `9` nhóm chỉ số `A3 V1.1`, ma trận nhầm lẫn chuẩn hóa, đường cong hội tụ FL và bảng chênh lệch độ trễ tách lớp). | `P2-W7-A2`, `P2-W7-B3` | Báo cáo thực nghiệm Giai đoạn 2 hoàn chỉnh kèm bộ đồ thị chuẩn IEEE. | `02/01` |
| `P2-W7-A4` | **A4** | Biên soạn mục giới hạn mô hình và danh mục tình huống biên có thể ảnh hưởng tới buổi Demo Giai đoạn 2 kèm phương án ứng phó. | `P2-W6-A4`, `P2-W7-C4` | Tài liệu `phase2_demo_risks.md` kèm kịch bản dự phòng buổi Demo. | `02/01` |
| `P2-W7-B1` | **B1** | Chốt bộ phân vùng dữ liệu và bảng thống kê số mẫu chính xác của từng nút phục vụ buổi Demo Giai đoạn 2. | `P2-W6-B1` | Tệp `demo_partitions.md` và manifest khóa ngày `31/12`. | `31/12` |
| `P2-W7-B2` | **B2** | Kiểm thử tái lập dữ liệu và hạt giống `[42, 43, 44]` trên toàn bộ kịch bản demo, đối chiếu sai lệch giữa các lần chạy. | `P2-W7-B1` | Nhật ký xác minh tái lập hạt giống Đạt `100%`. | `01/01` |
| `P2-W7-B3` | **B3** | Ổn định kịch bản huấn luyện FL đa vòng phục vụ demo, xuất đủ cấu hình, checkpoints và đồ thị hội tụ theo vòng học. | `P2-W7-A2`, `P2-W7-C2` | Kịch bản multi-round FL chạy mượt, xuất đủ artifacts trình diễn. | `01/01` |
| `P2-W7-C1` | **C1** | Bảo đảm đường ống tiền xử lý dữ liệu chạy tái lập bằng `1` lệnh phục vụ kiểm chứng và demo. | `P2-W6-C1` | Lệnh tái chạy pipeline Đạt trên môi trường sạch. | `31/12` |
| `P2-W7-C2` | **C2** | Chạy kiểm thử tích hợp toàn luồng FL (`CFG-A`), đo **độ trễ vòng học (`fl_communication_ms`)** và **băng thông truyền tải (`REQ-10` mốc nền)** chuẩn bị đối chứng Giai đoạn 3. | `P2-W6-C2`, `P2-W7-B3` | Báo cáo số đo độ trễ và băng thông nền của `CFG-A` (FL thuần). | `02/01` |
| `P2-W7-C3` | **C3** | Kiểm định hoàn thiện hợp đồng trọng số (`sgod-torch-bin-v1` + `hash_contract.md` bản chốt) trên checkpoint đóng băng để sẵn sàng nối Blockchain đầu Tuần 8 (`04/01/2027`). | `P2-W7-A2`, `P2-W6-C3` | Báo cáo sẵn sàng hợp đồng Hash/Weights (`hash_ready_gd3.md`). | `02/01` |
| `P2-W7-C4` | **C4** | Đóng toàn bộ lỗi chặn demo (*blocker*), hoàn thiện script chạy demo `1` lệnh, lưu toàn bộ nhật ký kiểm thử và ký xác nhận QA trước `02–03/01`. | Toàn nhóm | Bản phát hành `v1.0-phase2` trên GitHub nhóm kèm xác nhận QA. | `02/01` |

---

## Chương 3. Quản lý Rủi ro Chuyển tiếp và Checklist Demo Giai đoạn 2

### 3.1. Ma trận 6 Rủi ro Kỹ thuật Trọng yếu (Giai đoạn 1 → Giai đoạn 2)

| Mã | Rủi ro kỹ thuật | Mức độ | Dấu hiệu nhận diện sớm | Biện pháp phòng ngừa và Giảm nhẹ | Chủ trì |
|---|---|---|---|---|---|
| **R2-01** | **Tồn đọng `CARRY-OVER-P1` (`C2/C4`, `D-01`) kéo dài qua `09/12`** | **Cao** | Quá `08/12` chưa đóng `2 SKIP` ở `A2` hoặc chưa chốt `D-01`. | Ưu tiên tuyệt đối `CARRY-OVER-P1` trong `48` giờ đầu Tuần 4; nếu `D-01` chưa duyệt, kích hoạt ngay phương án dự phòng `can-train-and-test` [7] (`CC BY 4.0`). | `A1`, `C2`, `C4`, `B1` |
| **R2-02** | **Lệch `state_dict` khi nâng từ `MLP` sang `1D-CNN/LSTM`** | **Cao** | Bộ tuần tự hóa `C3` hoặc bộ tổng hợp `FedAvg` của `C2` phát sinh lỗi khi đổi cấu trúc tensor. | Khóa sớm `model_interface.md` (`09/12`) kèm trường bắt buộc `model_id` và `model_version`; `C3` viết kiểm thử `VERSION_MISMATCH` ở Tuần 6. | `A2`, `C2`, `C3` |
| **R2-03** | **Suy giảm `Macro-F1` hoặc phân kỳ nặng ở kịch bản Non-IID** | **Trung bình** | Mô hình hội tụ tốt ở `IID` nhưng tụt mạnh ở `Label-skew` (`Dirichlet α = 0,5`). | Khởi đầu bằng `MLP` ổn định, kiểm soát tốc độ học và số epoch cục bộ (`E = 1..2`); báo cáo trung thực mức đánh đổi `ΔMacro-F1` giữa `IID` và `Non-IID`. | `A2`, `A3`, `B1–B3` |
| **R2-04** | **Rò rỉ tập Kiểm thử hoặc dùng đường tắt `CAN ID` không kiểm soát** | **Cao** | Điểm Kiểm thử cao bất thường ngay vòng 1 hoặc `23f` cao nhưng `22f` tụt sâu. | Bắt buộc chia Client `Train-only` sau `Purged Temporal Split`, chạy `verify_partitions.py` (`0` giao cắt), bật `checkpoint_frozen = True`, và luôn đối chứng song song `23f` so với `22f`. | `B1`, `B2`, `A3` |
| **R2-05** | **Khác biệt môi trường Python và phần cứng CPU/GPU giữa các máy** | **Trung bình** | Mã nguồn chạy đạt trên máy `A2` nhưng gặp lỗi khi `B3/C2/C4` thực thi. | `C4` khóa 1 phiên bản `Python` chuẩn (`3.11/3.12`) cùng `Dockerfile` và `requirements.txt` ngay đầu Tuần 4; ép chuẩn hóa `CPU float32` khi trao đổi trọng số. | `C4`, `C3` |
| **R2-06** | **Tràn RAM hoặc nghẽn I/O khi chạy đồng thời nhiều nút FL** | **Trung bình** | Khởi chạy `3–5` `Flower Client` song song gây lỗi tràn bộ nhớ (*OOM*). | Áp dụng nạp theo lô (*chunked/memmap dataloader* của `C1`), chạy ổn định ở `K = 3` trước khi mở rộng `K = 5`, đo và công bố giới hạn phần cứng. | `C1`, `C4`, `B3` |

### 3.2. Checklist Nghiệm thu và Demo Giai đoạn 2 (`02–03/01/2027`)

| Mã Demo | Hạng mục kiểm định Demo Giai đoạn 2 | Chủ sở hữu | Tiêu chí đạt chuẩn bắt buộc | Trạng thái |
|---|---|---|---|---|
| **DM2-01** | **IDS Cục bộ (`CFG-0`)** | `A2`, `A3` | Chạy được script huấn luyện và đánh giá `MLP` (cùng `1D-CNN/LSTM` nếu đạt chuẩn) trên tập HCRL khóa, xuất đủ `Macro-F1`, `Benign FPR`, `FNR`, `AP`, `ROC-AUC`, ma trận nhầm lẫn và cặp `Ablation 23f / 22f`. | **Chưa thực hiện** |
| **DM2-02** | **Học liên kết (`CFG-A`)** | `B3`, `C2`, `B1` | Trình diễn trực tiếp tối thiểu `1` phiên FL đa vòng (`K ≥ 3` nút khách) bằng `Flower` và `FedAvg` trọng số theo `n_k` thực tế, kèm đồ thị hội tụ và bảng so sánh `IID` so với `Non-IID`. | **Chưa thực hiện** |
| **DM2-03** | **Tái lập và Đóng gói (`REQ-10`)** | `C4`, `C1`, `C2` | Khởi chạy bằng lệnh chuẩn theo `RUNBOOK.md` / Docker từ nhánh `main` thẻ `v1.0-phase2`, lưu đầy đủ nhật ký kiểm thử và số đo độ trễ/băng thông nền tách lớp. | **Chưa thực hiện** |
| **DM2-04** | **Sẵn sàng Giai đoạn 3 (Blockchain)** | `C3`, `A1`, `A4` | Kiểm thử round-trip `sgod-torch-bin-v1` đạt `100%` khớp `SHA-256` trên checkpoint đóng băng, chốt `hash_contract.md` sẵn sàng kết nối Smart Contract (`G5–G6`) ngay đầu Tuần 8 (`04/01/2027`). | **Chưa thực hiện** |

### 3.3. Quy ước quản trị ClickUp và kỷ luật kiểm soát phiên bản Giai đoạn 2

1. **Chuẩn mã đầu việc:** Giữ nguyên mã định danh `P2-W4-A1` → `P2-W7-C4` trên ClickUp và gắn trực tiếp vào tiêu đề Pull Request (`[P2-W5-B3] ...`) để truy vết `1–1` với biên bản nghiệm thu.
2. **Vòng đời thẻ chuẩn:** Thống nhất 5 cột `Backlog → In Progress → PR / Review → Verified (A1/C4) → Done`; không chuyển trạng thái hoàn tất khi chưa đính kèm nhật ký chạy kiểm thử và đường dẫn commit/artifact.
3. **Kỷ luật không xung đột kho chung:** Mọi vị trí tuân thủ nguyên tắc tách không gian tên mô-đun đã kiểm chứng thành công ở Tuần 3 (`src/a2_input_spec/`, `training/w03_a3/`, `src/preprocessing/`, `src/data_validation/`) và luôn chạy kiểm thử hồi quy trước khi mở Pull Request.
4. **Cổng đóng băng (`Feature Freeze 31/12/2026`):** Sau `23:59` ngày `31/12/2026`, nhánh `main` chỉ tiếp nhận bản vá lỗi chặn demo (*blocker*) và cập nhật báo cáo/đồ thị; không thay đổi kiến trúc mô hình hay định dạng `sgod-torch-bin-v1`.

---

## Tài liệu Tham khảo

### A. Công trình khoa học trích dẫn (Chuẩn IEEE)

- **[1]** A. Bounceur, M. Ibrahim, M. Saqib, N. Ahmed, S. Jabbar, M. M. Iqbal, Q. G. K. Safi, and A. Ahmad, "Privacy-preserving multiclass intrusion detection in in-vehicle CAN networks using federated learning," *Scientific Reports*, Nature Portfolio, 2026. DOI: `10.1038/s41598-026-64490-z`.
- **[2]** V.-D. Nguyen, A. Diro, N. Chilamkurti, W. Heyne, and K. T. Phan, "A Novel Blockchain-Enabled Federated Learning Scheme for IoT Anomaly Detection," *IEEE Transactions on Machine Learning in Communications and Networking (TMLCN)*, vol. 3, pp. 798–813, Jul. 2025. DOI: `10.1109/TMLCN.2025.3585842`.
- **[3]** F. Kausar, S. Hussain, K. Walker, and A. Imam, "Blockchain-Integrated Federated Learning Framework for Detecting False Data Injection Attacks in Power Systems With Homomorphic Encryption," *IEEE Open Access Journal of Power and Energy (OAJPE)*, vol. 12, Nov. 2025. DOI: `10.1109/OAJPE.2025.3631069`.
- **[4]** O. A. Oyedemi, M. O. Ajinaja, and Y. E. Ogunwale, "A Hybrid Federated Learning and Blockchain Framework for Privacy-Preserving Intrusion Detection in IoT Networks," *Cureus Journal of Computer Science*, Jun. 2026. DOI: `10.7759/s44389-026-00128-5`.
- **[5]** B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data," in *Proc. 20th Int. Conf. Artificial Intelligence and Statistics (AISTATS)*, PMLR, vol. 54, pp. 1273–1282, 2017.
- **[6]** H. M. Song, J. Woo, and H. K. Kim, "In-vehicle network intrusion detection using deep convolutional neural network," *Vehicular Communications*, vol. 21, p. 100198, 2020 (HCRL Car-Hacking Dataset).
- **[7]** B. Lampe and W. Meng, "can-train-and-test: A new CAN intrusion detection dataset," *Computers & Security*, 2024 (Giấy phép `CC BY 4.0`).
- **[8]** P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, "Machine learning with adversaries: Byzantine tolerant gradient descent," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.

### B. Hồ sơ nội bộ liên kết (Nhóm 6 – UTH, Giai đoạn 1)

- **Biên bản Review đồng hành:** `A1-W3-01 V1.1 FINAL` (*Báo cáo Review Tổng quan Giai đoạn 1 và Thiết kế Đầu vào cho IDS*, `04/12/2026`).
- **Kiến trúc & Gói bàn giao làm nền Giai đoạn 2:** `A1-W2-01 V2.2`; `A2` (`commit 75f8886`, `src/a2_input_spec/`); `A3` (`V1.1`, `PR #17`, `Phase2Evaluator`); `A4` (`V1.1`); `B1–B3` (`PR #5, #12, #15`); `C1` (`PR #14`); `C3` (`PR #13, #16`, `hash_contract.md` Draft v0.2).
