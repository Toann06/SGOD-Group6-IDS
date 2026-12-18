# SGOD-P1-W03-A1 · BÁO CÁO REVIEW TỔNG QUAN GIAI ĐOẠN 1 VÀ THIẾT KẾ ĐẦU VÀO CHO IDS (A1-W3-01)

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Tên đề tài chính thức** | Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán *(tên gọi nội bộ: SGOD FL-BC-IDS)* |
| **Đơn vị & Nhóm thực hiện** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6 |
| **Mã nhiệm vụ & Giai đoạn** | `SGOD-P1-W03-A1` · Giai đoạn 1 – Tuần 3 (`30/11/2026 – 06/12/2026`, mốc rà soát khóa `04/12/2026`) |
| **Nội dung nhiệm vụ** | Review tài liệu tổng quan Giai đoạn 1, kiểm định thiết kế đầu vào cho IDS (`G1 → G2`), truy vết đóng 10 vấn đề Tuần 2 (`IR-01..10`) và đánh giá mức độ sẵn sàng chuyển sang Giai đoạn 2 |
| **Tác giả** | **Trương Trọng Tấn** *(Trưởng Nhóm A – Phụ trách vị trí A1: Yêu cầu, Kiến trúc hệ thống & Review tích hợp)* |

---

## Tóm tắt Điều hành

Tiếp nối hồ sơ kiến trúc nền tảng Tuần 1 (`A1-01 V1.3`, `A1-02 R4.3`, `REQ-01 V1.3`) và báo cáo rà soát giao diện liên nhóm Tuần 2 (`A1-W2-01 V2.2`, `A1-W2-02 V2.2`), tài liệu **`A1-W3-01` phiên bản `V1.1 FINAL`** (`04/12/2026`) ghi nhận kết quả **kiểm chứng độc lập ở cấp độ mã nguồn, kiểm thử thực thi và mã băm `SHA-256`** trên toàn bộ **8 gói bàn giao Tuần 3** đã tiếp nhận từ kho chung `Toann06/SGOD-Group6-IDS` và thư mục tổng hợp `SGOD_Tuan_3` (`A2`, `A3`, `A4`, `B1`, `B2`, `B3`, `C1`, `C3`), đồng thời xác định rõ các tồn đọng chuyển tiếp sang đầu Tuần 4:

1. **Tổng quan tiến độ tích hợp toàn nhóm tại mốc `04/12/2026`:** Đã có **4 gói hợp nhất vào nhánh `main`** (`B1` PR `#5`, `B2` PR `#12`, `C1` PR `#14`, `C3` PR `#13`), **3 Pull Request đang mở ở trạng thái sạch, `0` xung đột** (`B3` PR `#15`, `C3` PR `#16`, `A3` PR `#17`), **1 nhánh hoàn thiện `0` xung đột chờ bấm mở PR** (`A2` nhánh `feature/P1-W3-A2-ids-input-spec`, `commit 75f8886`) và **1 gói hoàn thiện cục bộ chờ đẩy PR** (`A4 V1.1`). Hai vị trí **`C2`** và **`C4`** chưa ghi nhận bản cập nhật Tuần 3 mới trên kho chung tính đến tối `04/12/2026` và được đưa vào danh mục chuyển tiếp ưu tiên đầu Tuần 4 (`CARRY-OVER-P1`).
2. **Xác nhận bằng chứng kiểm thử độc lập vượt trội trên toàn bộ đường ống mô phỏng & kiểm định:** Bộ kiểm thử chéo toàn kho do `A2` thực thi sau khi tách gói sang `src/a2_input_spec/` đạt **`310` ca kiểm thử Đạt, `1` ca bỏ qua** (ca smoke test đọc trực tiếp toàn tập HCRL thô cần biến môi trường `SGOD_HCRL_RAW`); `A3 V1.1` đạt **`41/41` ca kiểm thử Đạt** (`21/21` `SHA-256` khớp trên Git); `A4 V1.1` đạt **`12/12` ca kiểm thử Đạt** (`22/22` `SHA-256`); `C3 PR #16` đạt **`31/31` kiểm thử C3**, **`71/71` hồi quy B2** và **`166/166` toàn bộ `tests/preprocessing`** (`6/6` `SHA-256` khớp tuyệt đối trên Git).
3. **Đóng dứt điểm các rủi ro kiến trúc và kỹ thuật trọng yếu của Tuần 2:** Đã giải quyết hoàn toàn xung đột không gian tên `src/preprocessing.py` của `A2` (`src/a2_input_spec/`), lỗi đọc CSV theo `DLC` và kiểm định `timestamp` trong `transform()` của `C3/B2` (`IR-02`), lỗ hổng chưa triển khai `Purged Temporal Split` & `Dual-Schema 1.0.0` của `A3` (`IR-08`), và lệch ký hiệu minh họa `Tensor (16, 12)` của `A4` (`IR-09`). Đặc biệt, phát hiện định lượng `K2` của `B1` (`shared_tail_policy = "keep"` khiến tập Test còn `0,00%` tấn công) đã được mã hóa thành cảnh báo tự động `K2_WARNING` trong `A3 V1.1`.
4. **Đề xuất quyết định nghiệm thu Giai đoạn 1 (`06/12/2026`):** **Đủ điều kiện nghiệm thu có điều kiện để mở cổng sang Giai đoạn 2**, kèm `3` điều kiện đóng trong `48–72` giờ đầu Tuần 4: (i) Giảng viên hướng dẫn (Mentor **ThS. Bùi Văn Thượng**) phê duyệt `8` quyết định kỹ thuật mở (`D-01`, `D-02`, `DEC-002..008`, `D-06`); (ii) `C4` hoàn tất gộp `PR #15, #16, #17`, PR `A2` và `A4` vào `main`; và (iii) `C1 → C2` xuất lát cắt/toàn tập HCRL liên tục sạch (`13,99` triệu dòng sau loại đoạn đuôi) để đóng `2` mục bỏ qua cuối cùng ở `A2` trước cổng bàn giao `09/12`.

---

## Chương 1. Mục đích, Quy ước Trạng thái và Đánh giá 4 Tiêu chí Nghiệm thu Giai đoạn 1

### 1.1. Mục đích và phương pháp kiểm chứng độc lập của A1

Theo kế hoạch triển khai bốn giai đoạn của Nhóm 6, nhiệm vụ của vị trí **A1** trong Tuần 3 là **rà soát tài liệu tổng quan Giai đoạn 1, kiểm định thiết kế đầu vào cho IDS (`G1 → G2`) và chốt backlog Giai đoạn 2**. Khác với bản nháp khung `V1.0` phát hành đầu tuần, bản **`V1.1 FINAL`** này áp dụng kỷ luật kiểm chứng bằng chứng thực tế trên ba lớp:

- **Lớp 1 — Kiểm chứng Git và cấu trúc kho chung:** Đối chiếu trực tiếp nhánh `main`, các nhánh tính năng và các Pull Request (`#5`, `#12`, `#13`, `#14`, `#15`, `#16`, `#17`) trên kho `Toann06/SGOD-Group6-IDS` nhằm kiểm tra xung đột tệp, xung đột không gian tên gói Python, cấu hình `.gitignore`/`.gitattributes` và chuẩn xuống dòng `LF`.
- **Lớp 2 — Kiểm chứng thực thi mã nguồn và tính toàn vẹn `SHA-256`:** Chạy trực tiếp bộ kiểm thử đơn vị của `A3` (`41/41`), `A4` (`12/12`), `B1` (`6/6`), `B3` (`3/3`), kiểm toán `16/16` mảng `.npz` của `A2 v2.1`, và xác minh mã băm `SHA-256` ở cấp độ Git blob cho `C3 PR #16` (`6/6`), `A2` (`9/9` hồ sơ báo cáo), `A3` (`21/21`) và `A4` (`22/22`).
- **Lớp 3 — Đối chiếu nhất quán học thuật và hợp đồng dữ liệu:** Kiểm tra chéo số liệu tập dữ liệu `HCRL Car-Hacking` [6], ánh xạ nhãn `5` lớp / nhị phân, danh sách đặc trưng `18 / 23 / 22` cột, `12` cột cấm rò rỉ và trạng thái các quyết định mở trình Mentor ngày `06/12/2026`.

### 1.2. Hệ quy ước trạng thái tiếng Việt thống nhất

Toàn bộ hồ sơ `A1-W3-01` và `A1-W3-02` sử dụng thống nhất sáu nhãn trạng thái tiếng Việt rõ nghĩa (đồng bộ với `A3 V1.1` và `A4 V1.1`):

- **Đã xác minh:** Đã hoàn tất triển khai, kiểm chứng bằng mã nguồn/kiểm thử thực thi hoặc đối chiếu mã băm đạt `100%` trong phạm vi Giai đoạn 1.
- **Đạt một phần:** Hạng mục lõi đã chạy thông trên dữ liệu mẫu/tổng hợp hoặc đã hoàn thiện một phần chuỗi liên nhóm, còn tồn đọng cụ thể chuyển tiếp sang đầu Tuần 4.
- **Đã kiểm soát:** Rủi ro hoặc điểm sai lệch đã có cơ chế tự động phát hiện/giảm thiểu trong mã nguồn, tiếp tục giám sát ở Giai đoạn 2–3.
- **Cần xử lý:** Hạng mục còn thiếu bàn giao, thiếu thao tác gộp PR hoặc lệch tài liệu kỹ thuật buộc phải đóng trước mốc bàn giao `09/12`.
- **Chưa thực hiện:** Công việc thuộc lộ trình triển khai chính thức của Giai đoạn 2–3.
- **Chờ phê duyệt:** Quyết định khoa học, pháp lý dữ liệu hoặc kiến trúc cần Giảng viên hướng dẫn (Mentor) xác nhận chính thức ngày `06/12/2026`.

### 1.3. Tổng hợp chấm điểm 4 Tiêu chí Nghiệm thu Giai đoạn 1 (`06/12/2026`)

| Mã DoD | Tiêu chí nghiệm thu Giai đoạn 1 | Chủ sở hữu chính | Bằng chứng kiểm chứng thực tế tại `04/12/2026` | Trạng thái đánh giá |
|---|---|---|---|---|
| **GĐ1-01** | **Báo cáo tổng quan Giai đoạn 1 hoàn chỉnh** | `A1–A4`, `B1–B2` | Đầy đủ hồ sơ lý thuyết & kiến trúc `A1 V2.2`, từ điển dữ liệu thật `B1` (`K2`), đặc tả `B2`, báo cáo `A2 v2.1`, `A3 V1.1` (`12` trang), `A4 V1.1` (`19` trang); còn `8` quyết định chờ Mentor chốt `06/12`. | **Đã xác minh** *(chờ chốt quyết định Mentor)* |
| **GĐ1-02** | **Scripts tiền xử lý và pipeline chạy tái lập** | `C1`, `C3`, `B1`, `B2` | `C1` CLI đã merge `main` (`PR #14`); `B2` & `C3` (`PR #16`) đạt `31/31` C3, `71/71` B2 baseline, `166/166` `tests/preprocessing`, `6/6` `SHA-256`; còn ca chạy trọn `13,99` triệu dòng HCRL thật (tách khỏi CI do dung lượng lớn). | **Đạt một phần** *(chờ chạy full HCRL thật)* |
| **GĐ1-03** | **Dữ liệu và Tensor đầu vào sẵn sàng cho IDS (`G1 → G2`)** | `C2`, `A2`, `A3`, `B3` | `A2` (`commit 75f8886`) đạt `79/79` A2, `310` ca toàn repo, `89 PASS / 0 FAIL / 2 SKIP`; `A3 V1.1` (`PR #17`) đạt `41/41` và kiểm toán `16/16` mảng `.npz`; `B3` (`PR #15`) đạt `3/3`; còn thiếu gói `C2` W03 xuất chuỗi HCRL thật đóng `2 SKIP`. | **Đạt một phần** *(chờ bàn giao `C2`)* |
| **GĐ1-04** | **Kho mã nguồn hợp nhất, hướng dẫn chạy và kiểm thử xanh** | `C4` + Toàn nhóm | Kho `Toann06/SGOD-Group6-IDS` đã có `B1`, `B2`, `C1`, `C3 PR #13` trên `main`; `PR #15` (`B3`), `PR #16` (`C3`), `PR #17` (`A3`) và nhánh `A2` (`75f8886`) đều `0` xung đột; cần `A2/A4` mở PR và `C4` gộp chốt trên `main`. | **Đạt một phần** *(chờ gộp PR cuối & `C4`)* |

---

## Chương 2. Kết quả Review Báo cáo Tổng quan Giai đoạn 1 (`RV-01` → `RV-08`)

Toàn bộ hệ thống báo cáo của Nhóm A và Nhóm B trong Tuần 1–3 đã được A1 rà soát chéo theo 8 tiêu chuẩn nhất quán học thuật và kiến trúc:

| Mã | Hạng mục rà soát | Kết quả đối chiếu thực tế trên hồ sơ Tuần 3 (`04/12/2026`) | Nguồn kiểm chứng | Trạng thái |
|---|---|---|---|---|
| **RV-01** | **Mục tiêu và phạm vi đề tài** | Khớp tuyệt đối tên đề tài `SGOD FL-BC-IDS`, `3` trụ cột kỹ thuật (IDS mạng CAN [1], Học liên kết `FedAvg` [5], Kiểm chứng toàn vẹn Blockchain [2]–[4]), không tự mở rộng phạm vi vượt khung 4 giai đoạn. | `A1-01 V1.3`, `REQ-01 V1.3`, `A3 V1.1`, `A4 V1.1` | **Đã xác minh** |
| **RV-02** | **Tách bạch hai lớp bảo mật** | Đã tách bạch rõ Lớp 1 (*Integrity* — băm `SHA-256` chống sửa đổi đường truyền) với Lớp 2 (*Benignness* — phòng thủ đầu độc mô hình `Krum` [8] / `Median` theo `D-06`), không đánh đồng công dụng Blockchain. | `A1-W2-01 V2.2`, `A4 V1.1`, `A3 V1.1` | **Đã xác minh** |
| **RV-03** | **Số liệu tập dữ liệu và EDA thật** | Thống nhất chính xác từng dòng từ `B1 W03`: `17.558.346` bản ghi hợp lệ (`1` dòng lỗi ở `normal_run_data.txt` dòng `988.872`), đoạn đuôi lặp `891.068 × 4 = 3.564.272` dòng, còn lại `13.994.074` dòng sạch sau `exclude` (`2.331.517` tấn công = `16,66%`, tỷ lệ `5,0:1` so với `13,28%` / `6,5:1` thô). | `B1 data_dictionary_v1.md`, `A3 V1.1`, `A4 V1.1` | **Đã xác minh** |
| **RV-04** | **Tính pháp lý và phương án dự phòng dữ liệu** | Mọi báo cáo (`A2`, `A3`, `A4`, `B1`) đều ghi rõ điều khoản sử dụng học thuật của `HCRL Car-Hacking` [6] đang chờ xác nhận bằng văn bản (`D-01`) và duy trì bộ dự phòng đa xe `can-train-and-test` [7] (`CC BY 4.0`). | `A1`, `B1 W03`, `A3 V1.1`, `A4 V1.1` | **Chờ phê duyệt** |
| **RV-05** | **Hệ mã chuẩn không xung đột** | Thống nhất mã luồng dữ liệu `DF-01..06`, luồng trọng số `WF-01..08`, cấu hình thực nghiệm `CFG-0 / A / B / C` (ánh xạ `B0 / B1 / B2` của `A3`), cổng kiểm định `G1–G6` và ranh giới tin cậy `TB-1..3`. | `A1-W2-01 V2.2`, `A3 V1.1`, `A4 V1.1` | **Đã xác minh** |
| **RV-06** | **Khớp dẫn chiếu an ninh và quyền riêng tư (`A4`)** | `A4 V1.1` đã giải thích rõ `Tensor (16, 12)` chỉ là minh họa, dẫn chiếu đúng về `3` hồ sơ `18 / 23 / 22` của `A2 v2.1`, đồng thời bổ sung đánh giá rủi ro liên kết chéo vòng (*cross-round linkability*) và giới hạn dữ liệu đơn xe (`PRV-02`). | `SGOD_Tuan_3/P1_W03_A4` (`V1.1`) | **Đã xác minh** |
| **RV-07** | **Trung thực về phạm vi kiểm chứng** | Toàn bộ gói `A2`, `A3`, `A4`, `C3` đều gắn nhãn tường minh dữ liệu kiểm thử là mẫu/tổng hợp (`is_mock_or_sample: true`), tách biệt rõ kiểm thử tự động trên dữ liệu tổng hợp với nghiệm thu toàn tập HCRL `17,55` triệu dòng. | `A2`, `A3 V1.1`, `A4 V1.1`, `C3 PR #16` | **Đã xác minh** |
| **RV-08** | **Chuẩn xuất bản học thuật và trích dẫn IEEE** | Các báo cáo chính thức (`A1`, `A2`, `A3 V1.1`, `A4 V1.1`) đạt chuẩn tiếng Việt học thuật, `0` lỗi ký tự LaTeX thô, đầy đủ sơ đồ độ phân giải cao, bảng biểu rõ cột và trích dẫn chuẩn IEEE `[1]–[8]`. | Bản PDF/DOCX các gói `A1–A4` | **Đã xác minh** |

---

## Chương 3. Kết quả Kiểm định Thiết kế Đầu vào cho IDS (`G1 → G2`, `INP-01` → `INP-10`)

Bảng dưới ghi nhận kết quả kiểm định chi tiết 10 tiêu chí kỹ thuật bắt buộc đối với thiết kế đầu vào cho mô hình IDS (`MLP`, `1D-CNN`, `LSTM`) trước khi chuyển giao sang Tuần 4:

| Mã | Hạng mục kiểm định Đầu vào IDS | Bằng chứng thực tế và phát hiện kỹ thuật tại `04/12/2026` | Chủ sở hữu | Trạng thái |
|---|---|---|---|---|
| **INP-01** | **CLI Pipeline tiền xử lý (`C1`)** | `C1` (`PR #14` đã merge `main`) hoàn thiện CLI tiền xử lý và các ca kiểm thử chuẩn hóa; tuy nhiên đường chạy xuất hàng loạt toàn tập HCRL thật (`13,99` triệu dòng) nối thẳng sang `C2` vẫn chưa có nhật ký thực thi đầy đủ. | `C1`, `C2` | **Đạt một phần** |
| **INP-02** | **Đọc chính xác theo `DLC ∈ {2, 5, 6, 8}`** | `C1` vượt qua mọi giá trị `DLC ∈ {0..8}`; `C3 PR #16` đã siết chặt `src/preprocessing/pipeline.py` (`parse_csv_row()` theo `len(row) != 3 + dlc + 1`), vượt `31/31` C3 và `166/166` `tests/preprocessing`. *(Lưu ý: tệp script phụ `scripts/data_validation/run_b2_validation.py` dòng `63, 66` vẫn đọc cứng `row[3:11]` và `row[11]`, cần C3 cập nhật hoặc đánh dấu ngừng dùng trong Tuần 4.)* | `C1`, `C3`, `B2` | **Đạt một phần** *(lõi `pipeline.py` đã đạt)* |
| **INP-03** | **Khóa Schema và kiểu dữ liệu `dtype=str` (`G1`)** | Cấu trúc cột chuẩn `Schema 1.0.0` và chuẩn xuống dòng `LF` đã được khóa bằng `.gitattributes` (`C3 PR #16`). Còn 2 điểm cần đồng bộ văn bản/enum: `SCHEMA_COLS` `16` trường so với `15` cột tài liệu (`C3` Mục 9.3) và chốt 1 bộ token `label_provenance` (`DEC-005`). | `B1`, `B2`, `C2` | **Đạt một phần** |
| **INP-04** | **Xử lý đoạn đuôi trùng và chống rò rỉ dữ liệu** | Phát hiện `K2` của `B1` chứng minh định lượng `shared_tail_policy = "keep"` khiến tập Test còn `0,00%` tấn công ở cả 4 CSV; `A2`, `B2` và `A3 V1.1` cùng khóa mặc định `exclude` (`13.994.074` dòng), chặn đủ `12` cột rò rỉ khỏi ma trận đặc trưng `X`. | `B1`, `B2`, `A2`, `A3` | **Đã kiểm soát** *(chờ chốt `DEC-002`)* |
| **INP-05** | **Kiểm chứng `Purge Gap 1%` lớn hơn cửa sổ lớn nhất** | `A3 V1.1` đã triển khai `purged_temporal_split()` kiểm định tự động `min(gap_train_val, gap_val_test) >= 1,0 s`, bảo toàn đơn điệu thời gian và `0` trùng `(source_file, source_line)` (`9/9` ca kiểm thử Đạt); cần chạy xác nhận lại số giây đệm thực tế trên từng tệp HCRL đầy đủ khi `C1 → C2` xuất toàn tập. | `A3`, `B2`, `A2` | **Đã xác minh** *(mã nguồn; chờ nhật ký full HCRL)* |
| **INP-06** | **Thống nhất xử lý byte thiếu bên trong `DLC`** | Mã nguồn `A2 v2.1` và kiểm thử `C3/B2` đã áp dụng từ chối byte thiếu trong `DLC` (`i < dlc`) và dùng riêng `payload_mask_0..7` cho phần đệm ngoài `DLC`; cần cập nhật đồng bộ 1 đoạn mô tả tương ứng trong `docs/preprocessing/feature_extraction_spec_v1.md` của `B2`. | `B2`, `A2` | **Cần xử lý** |
| **INP-07** | **Khóa Hồ sơ Đặc trưng và chuẩn hóa (`G2`)** | `A2 v2.1` (`src/a2_input_spec/feature_config.py`) và `A3 V1.1` (`experiment_config.json`) khớp 100% thứ tự cột cho `3` hồ sơ HCRL (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22` loại `CAN ID` chống học đường tắt `B1 K3`) cùng `mock_10`; còn chờ chốt hồ sơ huấn luyện chính (`DEC-007`) và chiến lược chuẩn hóa FL Non-IID. | `A2`, `A3`, `B2` | **Đã xác minh** *(hợp đồng; chờ chốt `DEC-007`)* |
| **INP-08** | **`A2` Sanity Check Tensor và kiểm toán `16` mảng `.npz`** | `A2` (`commit 75f8886`) đạt `89 PASS / 0 FAIL / 2 SKIP` (`reproducible = true`) và `310 passed` chéo toàn kho; `A3 V1.1` đã kiểm toán độc lập `16/16` mảng `.npz` của `A2` (`allow_pickle=False`, `100%` hữu hạn, khớp metadata) và ghi nhận `y_val`/`y_test` synthetic chỉ có lớp `[0]` (xác thực giá trị của chốt bảo vệ `Macro-F1 = None`). Còn `2 SKIP` chờ đầu ra `C2` trên chuỗi HCRL liên tục. | `A2`, `A3`, `C2` | **Đạt một phần** *(chờ `C2` đóng `2 SKIP`)* |
| **INP-09** | **Đồng bộ hợp đồng nhãn và khung đánh giá (`A3`)** | `A3 V1.1` (`PR #17`) hoàn thiện `Dual-Schema 1.0.0`, ánh xạ `5` lớp (`0..4`) và nhị phân (`0/1`), tách báo cáo `observed` so với `inferred`, cổng `checkpoint_frozen=True`, kiểm định đối chứng công bằng `are_runs_comparable()` và đạt `41/41` ca kiểm thử Đạt. | `A3` | **Đã xác minh** |
| **INP-10** | **Hợp nhất kho chung và sẵn sàng Dataloader FL** | `B3` (`PR #15`, `3/3` Đạt) hoàn tất `partition_readiness_checklist.md` sẵn sàng cho phân hoạch FL Tuần 4; `A2` đã giải quyết triệt để xung đột `src/a2_input_spec/`. Cần `C4` gộp các PR cuối vào `main`, khóa `Python` chuẩn (`3.11/3.12`) và chạy lại `smoke_test.py` sau khi hợp nhất. | `C4`, `B3`, `A2` | **Đạt một phần** *(chờ `C4` hợp nhất)* |

---

## Chương 4. Bảng Truy vết Đóng 10 Vấn đề Tuần 2 (`IR-01` → `IR-10`)

Đối chiếu trực tiếp danh mục 10 vấn đề kỹ thuật từ báo cáo `A1-W2-02 (V2.2)` với bằng chứng kiểm chứng thực tế ngày `04/12/2026`:

| Mã lỗi | Mức độ | Chủ sở hữu | Kết quả kiểm chứng thực tế tại `04/12/2026` | Trạng thái mới | Hướng xử lý tiếp theo |
|---|---|---|---|---|---|
| **IR-01** | **P0** | `B1`, `A1`, Mentor | Đã chuẩn bị đủ hồ sơ trích dẫn HCRL [6] và phương án dự phòng `can-train-and-test` [7] (`CC BY 4.0`); đang chờ xác nhận văn bản chính thức. | **Chờ phê duyệt** | Trình Mentor chốt ngày `06/12` (`D-01`). |
| **IR-02** | **P0** | `C3`, `B2` | `C3 PR #16` (`commit f25fb61`) đã sửa lõi `src/preprocessing/pipeline.py` (`parse_csv_row()` theo `3 + DLC + 1` và kiểm định `timestamp` hữu hạn trong `transform()`), đạt `31/31` C3 và `166/166` `tests/preprocessing`; tuy nhiên tệp script cũ `scripts/data_validation/run_b2_validation.py` (dòng `63, 66`) vẫn còn đọc cứng `row[3:11]` và `flag = row[11]`. | **Đạt một phần** | B2 xác nhận merge `PR #16`; C3 cập nhật hoặc đánh dấu ngừng dùng `run_b2_validation.py` ở Tuần 4 (`P2-W4-C3`). |
| **IR-03** | **P0** | `C1`, `C2` | `C1` đã merge `main` (`PR #14`); chưa nhận bản cập nhật Tuần 3 riêng của `C2` để xác nhận gỡ hàm đọc thiếu `dtype=str` và nối trọn chuỗi `G1 → G2`. | **Đạt một phần** | Gán `CARRY-OVER-P1` đầu Tuần 4 (`07–08/12`). |
| **IR-04** | **P0** | `C3`, `A4`, `A1` | `C3 PR #16` đã bổ sung `docs/blockchain/hash_contract.md` (`Draft v0.2`, `1.059` dòng) gồm `round_id`, `num_samples`, `nonce`, phân tách On-chain/Off-chain; chưa chốt duyệt chính thức. | **Đạt một phần** | Rà khớp với `sgod-torch-bin-v1` ở Tuần 4 (`P2-W4-C3`). |
| **IR-05** | **P1** | `B1–B3`, `C1`, `C3` | Đã khóa chuẩn `LF` qua `.gitattributes` (`C3 PR #16`); `A3 V1.1` & `A4 V1.1` chấp nhận song song 2 biến thể `label_provenance`; còn chờ chốt 1 token chuẩn duy nhất (`DEC-005`). | **Đạt một phần** | Chốt `DEC-005` tại phiên `06/12` (khuyến nghị `observed_flag` / `inferred_from_source`). |
| **IR-06** | **P1** | `B2`, `A2` | Mã nguồn `A2` và test `B2/C3` đã đồng nhất hành vi; còn cần cập nhật đồng bộ tài liệu `feature_extraction_spec_v1.md` và đối chiếu `SCHEMA_COLS` (`16` so với `15` cột). | **Cần xử lý** | `B2` cập nhật văn bản trước cổng `09/12`. |
| **IR-07** | **P1** | `C2`, `A2`, `B2` | `A2` đạt `0 NaN/Inf` trên `16/16` mảng `.npz` mẫu/tổng hợp; còn chờ chạy trên chuỗi HCRL liên tục do `C2` xuất để đóng hoàn toàn `2 SKIP`. | **Đạt một phần** | Gán `CARRY-OVER-P1` hoàn tất trước `09/12`. |
| **IR-08** | **P1** | `A3` | `A3 V1.1` (`PR #17`) đã nâng cấp hoàn chỉnh `Dual-Schema 1.0.0`, triển khai `purged_temporal_split()` + cảnh báo `K2`, kiểm toán `A2 .npz`, đạt `41/41` ca kiểm thử Đạt. | **Đã xác minh** | Approve và merge `PR #17` vào `main`. |
| **IR-09** | **P2** | `A4` | `A4 V1.1` (`SGOD_Tuan_3/P1_W03_A4`) đã chú thích rõ `Tensor (16, 12)` là minh họa, dẫn chiếu đủ `18/23/22` của `A2`, đạt `12/12` kiểm thử kiểm toán và `22/22` `SHA-256`. | **Đã xác minh** | Nhắc `A4` mở PR đẩy `V1.1` lên kho nhóm. |
| **IR-10** | **P2** | `C4` + Toàn nhóm | `A2` đã loại bỏ sạch xung đột `src/a2_input_spec/`; còn chờ mở PR `A2` & `A4`, gộp `PR #15, #16, #17` vào `main` và `C4` chạy chốt `smoke_test.py` tổng hợp sau merge. | **Đạt một phần** | `C4` hoàn tất gộp nhánh và khóa môi trường `07–08/12`. |

---

## Chương 5. Tổng hợp Tình trạng Kho chung GitHub và Đề xuất Nghiệm thu Giai đoạn 1

### 5.1. Ảnh chụp tình trạng toàn bộ 11 vị trí trên `Toann06/SGOD-Group6-IDS` (`04/12/2026`)

| Vị trí | Thành viên | Nhánh / Pull Request / Gói bàn giao | Bằng chứng kiểm thử & toàn vẹn đã xác minh | Hành động tiếp theo trước `06/12` |
|---|---|---|---|---|
| **A1** | Trương Trọng Tấn | `SGOD_P1_W03_A1` (`V1.1 FINAL`) | Hoàn thiện `A1-W3-01 V1.1`, `A1-W3-02 V1.1`, sơ đồ lộ trình `V1.1` và `SHA256SUMS.txt`. | Điều phối chốt `8` quyết định với Mentor `06/12`. |
| **A2** | Trúc Ngân (`trucngan1612`) | `feature/P1-W3-A2-ids-input-spec` (`75f8886`) | `79/79` A2, **`310 passed, 1 skipped`** toàn repo, `89 PASS / 0 FAIL / 2 SKIP`, `9/9` `SHA-256`, `0` xung đột `main`. | Mở Pull Request vào `main` để merge ngay. |
| **A3** | Nguyễn Quốc Việt | `PR #17` (`feature/P1-W3-A3-eval-framework`, `1a05899`) | **`41/41` ca kiểm thử Đạt**, `21/21` `SHA-256` khớp trên Git, kiểm toán `16/16` `.npz` A2, `0` xung đột `main`. | Approve và merge `PR #17` vào `main`. |
| **A4** | Huỳnh Lê Yến Nhi | `SGOD_Tuan_3/P1_W03_A4` (`V1.1`) | **`12/12` ca kiểm thử kiểm toán Đạt**, mẫu vượt qua `A2` (`97 PASS / 0 FAIL`), `22/22` `SHA-256`. | Mở PR đẩy `V1.1` lên kho chung và duyệt `PR #16`. |
| **B1** | `hiep018` | Đã merge `main` (`PR #5`) | **`6/6` ca kiểm thử Đạt**, `data_dictionary_v1.md`, phát hiện định lượng `K2` đoạn đuôi. | Đã hoàn tất Tuần 3; sẵn sàng `P2-W4-B1`. |
| **B2** | Huỳnh Nhật Huy (`nhathuy1945`) | Đã merge `main` (`PR #12`) | **`71/71` hồi quy baseline**, **`166/166`** `tests/preprocessing` (cùng `PR #16`). | Xác nhận đồng thuận `pipeline.py` ở `PR #16` & đồng bộ `IR-06`. |
| **B3** | `NNgDuy` | `PR #15` (`feature/P1-W3-B3-tensor-dataloader-review`) | **`3/3` ca kiểm thử Đạt**, hoàn tất `partition_readiness_checklist.md`. | Approve và merge `PR #15` vào `main`. |
| **C1** | Đặng Văn Tân | Đã merge `main` (`PR #14`) | CLI tiền xử lý merge `main`, toàn bộ unit test xanh (`1` skip biến môi trường HCRL). | Phối hợp `C2` chạy xuất lát cắt/full HCRL thật. |
| **C2** | Nam | Chưa thấy nhánh/PR Tuần 3 mới | Đã hoàn thành Tuần 2 (`P1-W02-C2`); chưa có bằng chứng W03 trên GitHub. | **Ưu tiên `CARRY-OVER-P1`** (`07–08/12`) đóng `IR-03/07`. |
| **C3** | Nguyễn Ánh | `PR #13` (đã merge) + `PR #16` (`f25fb61`) | **`31/31` C3**, `71/71` B2, `166/166` preprocessing, **`6/6` `SHA-256` khớp byte**, `0` đường dẫn cá nhân, `hash_contract.md` Draft v0.2. | Chờ B2 xác nhận `pipeline.py` để merge `PR #16`. |
| **C4** | `Toann06` | Chưa thấy nhánh/PR Tuần 3 mới | Khung repo `SGOD-Group6-IDS` đang vận hành ổn định từ Tuần 2. | **Ưu tiên `CARRY-OVER-P1`**: gộp toàn bộ PR vào `main` và chạy `smoke_test.py`. |

### 5.2. Danh mục 8 quyết định kỹ thuật trình Mentor phê duyệt ngày `06/12/2026`

Nhằm bảo đảm Giai đoạn 2 khởi chạy đúng tiến độ từ sáng `07/12/2026`, A1 tổng hợp gọn 8 quyết định cần Mentor chốt trực tiếp tại phiên nghiệm thu:

1. **`D-01` (Pháp lý dữ liệu):** Xác nhận phạm vi sử dụng học thuật cho `HCRL Car-Hacking` [6] hoặc kích hoạt bộ dự phòng đa xe `can-train-and-test` [7] (`CC BY 4.0`).
2. **`D-02` (Kiến trúc mô hình IDS):** Chốt lộ trình `MLP Baseline` (Tuần 4–5) mở rộng sang `1D-CNN` / `LSTM` có kiểm soát (Tuần 6).
3. **`DEC-002` (Chính sách đoạn đuôi `891.068 × 4` dòng):** Chốt phương án khuyến nghị **`exclude`** dựa trên bằng chứng định lượng `K2` của `B1` (`13.994.074` dòng sạch, tránh Test `0,00%` tấn công).
4. **`DEC-003` (Bài toán phân loại):** Chốt bài toán chính **Đa lớp `5` lớp (`normal, dos, fuzzy, gear, rpm`)** kèm đối chứng **Nhị phân (`normal, attack`)** bằng quy đổi `P(Attack) = 1 − P(Benign)`.
5. **`DEC-004` & `DEC-008` (Chia tập và Phân hoạch FL):** Chốt `Purged Temporal Split` (`70/15/15`, vùng đệm `1%`) và phân hoạch FL `Train-only` (`K = 3..5` nút khách, `Dirichlet α = 0,5`, công bố rõ giới hạn đơn xe).
6. **`DEC-005` (Chuẩn tên `label_provenance`):** Chốt 1 cặp giá trị thống nhất trên toàn pipeline (khuyến nghị `observed_flag` / `inferred_from_source`).
7. **`DEC-007` & `DEC-009` (Hồ sơ đặc trưng, cửa sổ chuỗi và chuẩn hóa FL):** Chốt hồ sơ chính (`hcrl_frame_18` hoặc `b2_baseline_a_23`) kèm cặp đối chứng bắt buộc loại bỏ `CAN ID` (`b2_baseline_b_22`), chính sách cửa sổ chuỗi / từ chối byte thiếu trong `DLC` (`within_dlc_missing = reject`) và chiến lược chuẩn hóa FL Non-IID.
8. **`D-06` (Phòng thủ Lớp 2 cho Giai đoạn 3):** Xác nhận hướng bộ lọc chống đầu độc (`Krum` [8] / `Coordinate-wise Median`) tách biệt với Lớp 1 Hash Blockchain để chuẩn bị thiết kế chi tiết cuối Giai đoạn 2.

*Ghi chú truy vết quyết định từ `A1-W2-01 V2.2`:* Cụm quyết định kiến trúc Blockchain **`D-03`**, **`D-04`** (nền tảng devnet `Ganache/Hardhat` so với mạng đích) và **`OI-08`** (vòng đời *Commit-before-Aggregate* so với *Verify-after-Commit*) được giữ nguyên trạng thái **Chờ phê duyệt** chuyển sang chốt đồng bộ cùng `docs/blockchain/hash_contract.md` (`Draft v0.2`) trước khi bước vào Giai đoạn 3 (`Tuần 8`).

---

## Chương 6. Kết luận và Kiến nghị Nghiệm thu Giai đoạn 1

Trên cơ sở kiểm chứng trực tiếp mã nguồn, chạy lại bộ kiểm thử và xác minh toàn vẹn `SHA-256` ngày `04/12/2026`, vị trí **A1 (Trương Trọng Tấn)** kiến nghị **Thông qua Nghiệm thu Giai đoạn 1 có điều kiện** và kích hoạt kế hoạch Giai đoạn 2 (`A1-W3-02 V1.1 FINAL`) từ ngày `07/12/2026` với ba mốc chốt tức thì trong `72` giờ đầu:

1. Phê duyệt `8` quyết định mở tại phiên họp Mentor ngày `06/12/2026`.
2. Gộp toàn bộ các PR sạch (`PR #15` của B3, `PR #16` của C3 sau xác nhận B2, `PR #17` của A3, PR mở mới của A2 và A4) vào nhánh `main` của `Toann06/SGOD-Group6-IDS`.
3. Thực thi dứt điểm 2 mục chuyển tiếp `CARRY-OVER-P1` (`C1 → C2` xuất chuỗi HCRL liên tục đóng `2 SKIP` của `A2`, và `C4` khóa môi trường Python/Docker + chạy xanh `smoke_test.py`) trước cổng bàn giao **`09/12/2026`**.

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

### B. Hồ sơ kiểm chứng nội bộ dự án SGOD (Nhóm 6 – UTH, Giai đoạn 1)

- **Kiến trúc & Yêu cầu vị trí A1:** `A1-01 V1.3`, `A1-02 R4.3`, `REQ-01 V1.3` (Tuần 1); `A1-W2-01 V2.2` và `A1-W2-02 V2.2` (Tuần 2).
- **Hồ sơ & Mã nguồn Tuần 3 đã kiểm chứng (`04/12/2026`):** `A2` (`commit 75f8886`, `src/a2_input_spec/`, `310 passed`); `A3` (`V1.1`, `PR #17`, `41/41` Đạt); `A4` (`V1.1`, `12/12` Đạt); `B1` (`PR #5`, `6/6` Đạt, phát hiện `K2`); `B2` (`PR #12`, `166/166` Đạt); `B3` (`PR #15`, `3/3` Đạt); `C1` (`PR #14`); `C3` (`PR #13` & `PR #16`, `31/31` C3, `6/6` `SHA-256`).
