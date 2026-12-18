# BÁO CÁO NGHIÊN CỨU KỸ THUẬT NHIỆM VỤ A2 – DỰ ÁN SGOD

**Chủ đề:** Đặc tả Input Tensor, Thứ tự Đặc trưng (`FEATURE_ORDER`), Tiền xử lý Chống Rò rỉ Dữ liệu (`Data Leakage`), Tích hợp Liên nhóm (`G1–G6`) và Phân tích Bài toán Phân loại Binary / Multiclass cho Hệ thống Phát hiện Xâm nhập (IDS) trên Mạng CAN Bus

- **Mã nhiệm vụ & Yêu cầu liên quan:** `A2` | `REQ-01` (`AC-01..AC-07 PASS` tự kiểm tra đặc tả; `AC-08 PARTIAL / E-08 BLOCKED` chờ dữ liệu thực nghiệm hệ thống)
- **Phiên bản báo cáo:** `v2.0` *(Tái kiểm định toàn diện SGOD Tuần 1 + Tuần 2 & Đồng bộ mã nguồn `1.1.1-sanity`)*
- **Phiên bản đặc tả & mã nguồn tương ứng:** `0.1.0-mock` (`MOCK`, 10 chiều) | `Schema 1.0.0` (`PROPOSED`, 16–18 cột chuẩn hóa -> `18/22/23` chiều) | Sanity Check `1.1.1-sanity`
- **Trạng thái nghiệm thu:** `IMPLEMENTED & LOCAL-VERIFIED (MOCK + SYNTHETIC + B1 FIXTURE)` | `PENDING REVIEW (A3 / A1 / Mentor)` | `FULL REAL-DATA VALIDATION SKIPPED AT A2 (Awaiting raw delivery & 04/12 lock)`
- **Ngày hoàn thiện bản v2.0:** 02/12/2026

---

## Tóm tắt Điều hành

Dự án SGOD (Nhóm 6 – Khoa CNTT, Trường ĐH Giao thông Vận tải TP.HCM) xây dựng Hệ thống Phát hiện Xâm nhập (`Intrusion Detection System – IDS`) ứng dụng Học liên kết (`Federated Learning – FL`) và kiểm chứng tính toàn vẹn bằng Blockchain trên mạng điều khiển phân tán, ưu tiên miền ứng dụng mạng truyền thông trong xe (`CAN Bus`). Trong kiến trúc ba tầng `V2` (Tầng 1: Dữ liệu & Nút biên; Tầng 2: Máy chủ tổng hợp FL; Tầng 3: Blockchain kiểm chứng toàn vẹn), nhiệm vụ **A2** giữ vai trò thiết lập và kiểm chứng **hợp đồng dữ liệu đầu vào (`Input Data Contract`)** tại các cổng giao diện `G1` (Nhóm B/C1 -> Loader C2) và `G2` (Loader C2 -> Mô hình IDS/FL Client).

Báo cáo phiên bản `v2.0` này viết lại toàn diện các bản `v1.0-mock` (`25/11/2026`) và `v1.2` (`26/11/2026`) dựa trên tái kiểm định chéo toàn bộ tài liệu Tuần 1 (`SGOD_Tuan_1/`), Tuần 2 (`SGOD_Tuan_2/`), Thư viện nghiên cứu (`SGOD_RESEARCH_LIBRARY/`), và mã nguồn thực thi thực tế của `A2_IDS_INPUT_SPEC/`. Các kết quả cốt lõi đã xác minh gồm:

1. **Hợp đồng đa schema có kiểm soát phiên bản:** Bảo toàn tương thích ngược `0.1.0-mock` (`mock_10`: 10 đặc trưng, khớp `A3 v0.5`) đồng thời triển khai đầy đủ `Schema 1.0.0` (`PROPOSED`) cho dữ liệu chuẩn hóa `16–18` cột của `B1/B2/B3/C1` qua ba profile: `hcrl_frame_18` (`18` chiều), `b2_baseline_a_23` (`23` chiều, có `can_id_int` + 5 đặc trưng thời gian nhân quả) và `b2_baseline_b_22` (`22` chiều, loại bỏ `can_id_int` theo hướng kiểm chứng ablation `no_can_id` của `A4`).
2. **Tiền xử lý chống rò rỉ dữ liệu & sửa sai sót tài liệu tham khảo:** Phản biện tường minh hai lỗ hổng thực nghiệm trong công trình trụ cột `[R01]` (lỗi nhầm tên tập dữ liệu `CICIoT2024`/`CICIoV2024` trong chính Abstract PDF và thao tác `upsampling`/`Standard Scaling` trước khi chia tách tập) cùng quy tắc xóa bản ghi trùng của `[R04]`; triển khai đường ống *split-first* với `purged_temporal_split` (`70/15/15`, Purge Gap `1%` đảm bảo `INP-05`: $g_{\text{purge}} > \Delta_{\text{window}}$), cô lập đoạn đuôi trùng `891.068` dòng (`DEC-002`: `exclude`/`isolate`/`keep`), chặn cứng 12 cột định danh/nhãn (`EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS`), giữ bản ghi CAN tuần hoàn hợp lệ, và giải mã chuẩn chuỗi hex 2 ký tự lẫn phân biệt byte `0x00` thật với padding ngoài DLC.
3. **Bằng chứng kiểm thử tự động & tái lập trên mã nguồn A2 (`1.1.1-sanity`):** Thực thi thực tế trên `Python 3.13.9` (`pytest 8.4.2`, `numpy 2.3.5`, `pandas 2.3.3`, `scikit-learn 1.7.2`) đạt **`77/77 pytest PASSED` (`41.25s`, 9 tệp test)**, trong đó mô-đun Sanity Check (`v1.1.1-sanity`, đã vá `M-01`, `M-02`, `M-03`) đạt **`17/17 PASSED`**, Sanity CLI đạt **`89 PASS / 0 FAIL / 2 SKIP`** (Tổng `91`, `exit_code = 0`), kiểm định SHA-256 trên cả ba gói `.npz` v1.1 đạt `PASS`, và kiểm chứng tái lập hai lần độc lập cho `reproducible = true` (`differences: []`).
4. **Minh bạch giới hạn & 9 mâu thuẫn liên nhóm:** Toàn bộ các hạng mục phụ thuộc bên ngoài vẫn tách bạch trung thực: 2 phép kiểm `GROUP_C_PIPELINE_OUTPUT_VALIDATION` và `REAL_RAW_HCRL_FULL_VALIDATION` tại A2 mang trạng thái **`SKIP`** (không quy đổi thành `PASS`) do chưa truyền đầu ra khóa mốc `04/12` từ Nhóm C và chưa đặt 5 tệp HCRL thô (`17.558.347` dòng) trong `./data/`. Mọi điểm mở (`D-01`, `D-02`, `DEC-002..009`, `IR-06`, chuẩn hóa FL Non-IID, Binary vs Multiclass, `REQ-01 AC-08`) được báo cáo đầy đủ kèm 9 mâu thuẫn thực tế giữa `A1..C4` để Nhóm trưởng và Mentor quyết định trước mốc `04/12`.

---

## Chương 1. Bối cảnh, Vai trò A2 và Tiến độ Thực tế SGOD (Tuần 1 – Tuần 2)

### 1.1. Đặt vấn đề kỹ thuật tại tầng Input của hệ thống FL-IDS + Blockchain
Trong mô hình Học liên kết kết hợp Blockchain bảo vệ mạng `CAN Bus` (`Controller Area Network`), mỗi nút biên (`Edge Node` / giả lập `FL Client`) huấn luyện mô hình IDS trên dữ liệu cục bộ rồi gửi cập nhật trọng số lên máy chủ tổng hợp `FedAvg`, đồng thời sử dụng mã băm `SHA-256` để kiểm chứng tính toàn vẹn thông qua Blockchain. Một hợp đồng dữ liệu đầu vào lỏng lẻo gây ra bốn rủi ro trực tiếp:

1. **Lệch thứ tự hoặc ngữ nghĩa đặc trưng (`Training–Serving / Cross-Client Skew`):** Mô hình chỉ đọc mảng số theo chỉ số cột `0 .. d - 1`; chỉ cần một client hoặc file CSV đảo thứ tự hai cột hay hiểu nhầm chuỗi hex `"10"` thành thập phân `10` (thay vì `16`) sẽ khiến đầu ra mô hình mất ý nghĩa mà không văng lỗi kích thước tensor.
2. **Rò rỉ dữ liệu (`Data Leakage`):** Rò rỉ từ định danh/nhãn (`flag_raw`, `attack_type`, `label`, `source_file`, `timestamp`), rò rỉ thống kê do fit bộ chuẩn hóa trước khi tách tập, rò rỉ thời gian do cửa sổ trượt vượt ranh giới `Train/Val/Test` hoặc do đoạn đuôi trùng lặp giữa các tệp kịch bản.
3. **Sập phép tổng hợp liên kết và băm kiểm chứng:** `FedAvg` cộng trọng số theo từng tọa độ lớp mạng; chỉ cần các client khác nhau về số chiều đầu vào `d` (`10`, `18`, `22`, `23`) hoặc số lớp `C` (`2` vs `5` vs `6`), kích thước vector tham số $w_k$ sẽ không khớp, làm gãy vòng FL và làm mất giá trị đối chiếu `SHA-256`.
4. **Ngộ nhận trạng thái kiểm thử:** Đánh đồng kết quả trên dữ liệu `MOCK` hoặc mẫu phân tầng nhỏ với nghiệm thu trên 17,55 triệu khung CAN thật dẫn tới sai lầm nghiêm trọng khi triển khai.

### 1.2. Đối chiếu tiến độ SGOD Tuần 1 -> Tuần 2 và vị trí của A2
Khác với thời điểm bản nháp đầu tiên ngày `25/11/2026` khi dữ liệu từ các nhóm khác chưa tập trung về workspace, hiện tại hệ sinh thái tài liệu và mã nguồn của dự án đã có đầy đủ sản phẩm của cả hai tuần đầu tiên:

| Khối / Thành viên | Sản phẩm Tuần 1 đã xác minh | Sản phẩm Tuần 2 đã xác minh | Giao điểm & tác động trực tiếp tới A2 |
|---|---|---|---|
| **A1** (Phạm vi, Use Case, REQ, Kiến trúc) | `A1-01 V1.3` (34 tr.), `A1-02 R4.3` (`UC-01..15`, `OI-01..12`), `REQ-01 V1.3` (`AC-01..07 PASS`, `AC-08 PARTIAL`), `Architecture V1.4 Clarified`. | `SGOD_A1_W02_Ra_giao_dien.md`, `Thuyet_minh_V2.docx`, `SGOD_Architecture_V2` (3 tầng, 6 cổng `G1–G6`). | Gắn chặt A2 với `REQ-01` và hai cổng `G1 -> G2`; giữ `D-01`, `D-02`, `AC-08` ở trạng thái mở. |
| **A3** (Protocol Chia tập & Đánh giá FL) | Tài liệu giao thức đánh giá `v0.x`, kịch bản đối chứng `B0/B1/B2`. | `Bao_cao_A3_W02_v0.5`, `experiment_config.json`, `25/25 unittest` trên `0.1.0-mock`; `Temporal/Purge = NOT_IMPLEMENTED`; nhận A2 `v1.2` (`PENDING REVIEW`). | A2 giữ `0.1.0-mock` cho demo A3, đồng thời cung cấp sẵn `purged_temporal_split` và phân tích `Fixed Protocol Scaling` theo khuyến nghị A3. |
| **A4** (Ranh giới Bảo mật & Threat Model) | Tài liệu bảo mật `V1.5` đặt mục tiêu `[TARGET/OPEN]`: `FPR < 1%`, `Latency < 5 ms`. | `SGOD-P1-W02-A4_v0.5`, Trust Boundaries `TB-1..3`, Data Flows `DF-1..5`, đề xuất `ablation no_can_id`, `SEC-01..10` (`Pending Review`). | Profile `b2_baseline_b_22` (bỏ `can_id_int`) đáp ứng trực tiếp đề xuất `no_can_id` của A4; làm rõ `(16, 12)` tại `DF-2` chỉ là minh họa. |
| **B1, B2, B3** (Dữ liệu thô HCRL, Đặc trưng & Mẫu) | B1 xác minh SHA-256 5 tệp HCRL; B2 `schema_v1` (16 cột); B3 `EDA v1` & `input_contract`. | B1 EDA full `17.558.347` dòng (`14/14` test fixture); B2 `Baseline-A (23) / Baseline-B (22)`, segment breaks, tail `exclude`, `71/71` test; B3 `labeled_sample.csv` `18` dòng (`13.994.074` pool, `3/3` test). | Tạo nền tảng thực nghiệm để A2 nâng cấp lên `Schema 1.0.0`, phát hiện và sửa bug đọc hex ở B2, đồng bộ chính sách `gap > 1.0s` và shared tail. |
| **C1, C2, C3, C4** (Cleaner, Loader, Validator, Hạ tầng) | C1 parser 16 cột (`79` test); C2 loader (`missing dtype=str` bug); C3 `metadata_spec v0.1` (`Draft`). | C1 `c1_cleaner.py` xuất **17 cột** full `17.558.346` dòng (`6/6` test); C2 `v0.3.0` chạy mẫu 18 dòng (`9/9` test, phát sinh `72 NaN` ở profile temporal); C3 `validator.py` (`17/17` unit dict 5 trường) & chạy full script; C4 `SGOD-Group6-IDS` + `smoke_test.py`. | Thúc đẩy A2 thiết kế cổng `--c1-c2-output` (`IR-07`/`INP-08`) đọc được cả 16–18 cột, tự động bắt lỗi `72 NaN` và chuẩn hóa hợp nhất `GĐ1-04`. |

---

## Chương 2. Cơ sở Khoa học và Phản biện Tài liệu (`R01`–`R05` & Tài liệu gốc HCRL)

Bộ thư viện `SGOD_RESEARCH_LIBRARY` gồm năm công trình `[R01]–[R05]` cùng hai công trình gốc của bộ dữ liệu `HCRL Car-Hacking` (`[HCRL-2016]`, `[HCRL-2020]`). Thay vì áp dụng máy móc các thiết lập từ những miền mạng khác, A2 thực hiện phân tích tổng hợp và phản biện từng phương pháp luận trước khi đưa vào đặc tả kỹ thuật.

### 2.1. Biểu diễn khung CAN và sự khác biệt giữa `CICIoV2024`, `Car-Hacking` và dữ liệu mạng IP
Trên đường truyền `CAN Bus` vật lý (`[R01]`, Mục 2.1, tr. 6–8, Hình 1), mỗi khung chứa trường `Arbitration ID` (`11-bit` chuẩn `[0, 2047]` hoặc `29-bit` mở rộng `[0, 536870911]`), `DLC` (`Data Length Code`, `4 bit` biểu diễn `0–8` byte), và vùng tải `DATA` (`0–8` byte), còn các trường `SOF`, `CRC`, `ACK`, `EOF` do bộ điều khiển CAN phần cứng xử lý.

Hai tài liệu `[HCRL-2016]` (Song, Kim & Kim, *ICOIN 2016*) và `[HCRL-2020]` (Song, Woo & Kim, *Vehicular Communications*, 2020) cho thấy đặc trưng phát hiện xâm nhập trên bus CAN dựa vào hai tín hiệu chính: (i) **nhịp thời gian giữa các khung (`time interval` / `IAT`)** vì tấn công `DoS` làm nén cực mạnh khoảng thời gian truyền, và (ii) **mẫu bit/byte theo chuỗi khung** cho `Spoofing` và `Fuzzy`. Trái lại, `[R02]` (`N-BaIoT`, 115 đặc trưng thống kê trên 5 cửa sổ 100 ms–1 phút), `[R04]` (`Bot-IoT`, luồng `Argus` và chọn lọc tương quan Pearson CFS, tr. 9–10) và `[R05]` (`CICIDS2017`, 80 đặc trưng) đều thuộc miền mạng TCP/UDP/IP. Do khung CAN **không có địa chỉ IP, cổng TCP hay khái niệm session**, không thể sao chép máy móc bộ đặc trưng của `[R02]`, `[R04]`, `[R05]` vào A2.

### 2.2. Hai phát hiện phản biện quan trọng trên tài liệu trụ cột `[R01]`
Kiểm tra trực tiếp toàn văn 53 trang PDF của `[R01]` (Bounceur và cộng sự, *Scientific Reports*, 2026, `s41598-026-64490-z_reference.pdf`) chỉ ra hai điểm kỹ thuật mà SGOD **không được phép lặp lại**:

1. **Sai lệch tên tập dữ liệu trong nội tại bài báo `[R01]`:** Trong phần Abstract (tr. 2) và Dataset Availability (tr. 50), chính nhóm tác giả `[R01]` ghi nhầm tên tập dữ liệu là `"CICIoT2024"`, trong khi liên kết Kaggle tại tr. 50 (`ciciov2024decimalcsv`), nội dung Mục 3.1–3.2, Bảng 2, Thuật toán 1 và Mục 4.7 (tr. 3, 18–20, 27, 47–48) thực tế sử dụng **`CICIoV2024`** — bộ dữ liệu CAN Bus dạng bảng thập phân đã trích xuất sẵn `ID` và `DATA_0..DATA_7`. Khi SGOD `A1-01` hoặc nhóm nghiên cứu đối chiếu `[R01]`, cần phân biệt rõ `CICIoV2024` (CAN Bus) với `CICIoT2024` (mạng IoT tổng quát) và `Car-Hacking` (bản ghi thô theo thời gian).
2. **Rò rỉ dữ liệu trong Thuật toán 1 (`Algorithm 1`, `[R01]`, tr. 27–28, Dòng 1–3):** `[R01]` mô tả bước `upsampling` lên 300.000 mẫu mỗi lớp và `Standard Scaling` trên toàn bộ tập dữ liệu $D$ **trước** khi phân chia cho 5 client và chia tỷ lệ 80:20 (`Train/Test`). Việc tính thống kê $\mu, \sigma$ hoặc nhân bản mẫu trước khi chia tập làm thông tin phân phối và bản sao từ `Test` rò rỉ sang `Train` (cũng ghi nhận Hình 6 và Hình 14 trong `[R01]` có ma trận nhầm lẫn gần như trùng khớp bất thường). Do đó, A2 bắt buộc thực thi kỷ luật ***split-first***: mọi bước chia tập phải hoàn tất trước khi ước lượng bất kỳ tham số imputer, scaler hay xử lý mất cân bằng nào.

### 2.3. Phản biện chính sách trùng lặp của `[R04]` và ràng buộc đồng bộ FL–Blockchain (`[R02]`, `[R03]`)
- **Xử lý trùng lặp (`Duplicates`) trên CAN Bus vs `[R04]`:** `[R04]` (Mục *Data cleaning*, tr. 7, Phương trình 1–7) định nghĩa tập định danh gây rò rỉ $F_{\text{id}} = \{\text{source IP, destination IP, timestamp, flow ID}\}$ và xóa mọi bản ghi trùng lặp (`Eq. 3–4`). Tuy nhiên, trên bus CAN có ECU phát định kỳ cùng một giá trị trạng thái vật lý (góc lái, tốc độ ổn định) lẫn tấn công `DoS` phát lặp khung `0x000`. Xóa trùng theo nội dung vector đặc trưng sẽ làm sai lệch hoàn toàn mật độ lưu lượng tự nhiên. A2 phân tách rạch ròi: **cấm xóa trùng mù quáng** (`duplicate_strategy='keep'` trên bản ghi hợp lệ theo chu kỳ ECU), chỉ kiểm toán **trùng định danh quan sát (`(source_file, source_line)`)** và cô lập **đoạn đuôi trùng lặp thu thập (`shared tail`)**.
- **Ràng buộc đồng bộ từ `[R02]` và `[R03]`:** `[R02]` (tr. 8) làm phẳng vector trọng số mô hình $W_i$ để tính khoảng cách phát hiện model poisoning, còn `[R03]` (tr. 6–7) và `[R04]` (Phương trình 22, 24, tr. 12–13) tính `SHA-256` trên vector cập nhật tham số. Vì vậy, toàn bộ các client trong một phiên FL của SGOD bắt buộc khóa cứng cùng `schema_version`, `feature_order`, số chiều $d$ và số lớp $C$.

### 2.4. Bảng tổng hợp đối chiếu tài liệu tham khảo

| Mã | Công trình (Tác giả, Năm, Nguồn) | Miền dữ liệu gốc | Kế thừa cho đặc tả A2 | Điều chỉnh / Giới hạn áp dụng tại SGOD |
|---|---|---|---|---|
| **`[R01]`** | Bounceur và cs. (2026), *Scientific Reports*, DOI: `10.1038/s41598-026-64490-z` | CAN Bus (`CICIoV2024`, 6 lớp) | Cấu trúc trường `ID, DLC, DATA_0..7`, loại metadata chuỗi/giờ, bài toán đa lớp CAN FL. | Sửa thứ tự scale/upsample trước split; không mặc định 5 client/20 round; lưu ý lỗi đánh máy `CICIoT2024` trong Abstract PDF. |
| **`[R02]`** | Nguyen và cs. (2025), *IEEE TMLCN*, Vol. 3, pp. 798–813, DOI: `10.1109/TMLCN.2025.3585842` | IoT Botnet (`N-BaIoT`, 115 đặc trưng) | Chuẩn hóa `MinMaxScaler`, tách $D_{\text{train}}/D_{\text{optimize}}/D_{\text{test}}$, đồng bộ chiều vector trọng số FL. | Không đưa 115 đặc trưng lưu lượng IP vào CAN Bus; mô hình Autoencoder giữ ở mức tham khảo. |
| **`[R03]`** | Kausar và cs. (2025), *IEEE OAJPE*, Vol. 12, pp. 819–832, DOI: `10.1109/OAJPE.2025.3631069` | Lưới điện CPPS (FDIA nhị phân) | Tách riêng tensor bảng vs chuỗi $T=10$ (`LSTM/Transformer`), `StandardScaler`, băm `SHA-256` đồng nhất cấu trúc. | Không thuộc domain CAN; mã hóa đồng cấu CKKS nằm ngoài phạm vi A2. |
| **`[R04]`** | Oyedemi và cs. (2026), *Cureus J. Comput. Sci.*, Vol. 3, DOI: `10.7759/s44389-026-00128-5` | IoT (`Bot-IoT` 5%, 5 lớp) | Chặn tập định danh $F_{\text{id}}$ chống leakage, đo `Benign FPR` và hiệu năng theo từng lớp. | Điều chỉnh bước xóa duplicate cho phù hợp khung CAN phát định kỳ. |
| **`[R05]`** | Bessaad và cs. (2023), *IEEE AMCAI*, pp. 1–7, DOI: `10.1109/AMCAI59331.2023.10431515` | Mạng IP (`CICIDS2017`) | Phân biệt **Cooperative IDS** chia sẻ cảnh báo qua Ethereum với **Federated Learning** chia sẻ trọng số. | Không phải FL và không lấy 80 đặc trưng `CICIDS2017`. |
| **`[HCRL-2016]`** | Song, Kim & Kim (2016), *ICOIN*, pp. 429–434 | CAN Bus trong xe | Cơ sở phân tích khoảng thời gian giữa các thông điệp CAN (`time interval / IAT`). | Kết hợp với thiết kế `segment_utils` và `gap > 1.0s` của B2/A2 để tránh lệch biên. |
| **`[HCRL-2020]`** | Song, Woo & Kim (2020), *Vehicular Communications*, Vol. 21, 100198, DOI: `10.1016/j.vehcom.2019.100198` | `HCRL Car-Hacking Dataset` | Chuẩn hóa ngữ nghĩa 4 kịch bản tấn công (`DoS, Fuzzy, Gear, RPM`) + `normal_run` và bản chất dữ liệu thật mà `B1–B3, C1–C4` đang xử lý. | Lưu ý các hiện tượng thực tế của tệp HCRL gốc (shared tail, shortcut ID, 1 dòng lỗi). |

---

## Chương 3. Phân tích Dữ liệu CAN Bus Thực tế (`HCRL Car-Hacking`) và Hiện trạng Nhóm B (`B1/B2/B3`)

Mặc dù A2 chưa chạy trực tiếp trên 5 tệp thô do `./data/` không chứa tệp gốc, toàn bộ thống kê định lượng của tập `HCRL Car-Hacking` đã được Nhóm B (`B1`, `B2`, `B3`) và Nhóm C (`C1`, `C3`) kiểm chứng độc lập trên dữ liệu thô xác thực `SHA-256`. Các tính chất vật lý sau chi phối trực tiếp thiết kế Schema và Pipeline của A2.

### 3.1. Quy mô thực tế và toàn vẹn 5 tệp nguồn `HCRL`
Tổng cộng 5 tệp thô chứa **`17.558.347`** bản ghi thô, trong đó **`17.558.346`** bản ghi hợp lệ và đúng **`1`** bản ghi lỗi tại dòng cuối `988.872` của `normal_run_data.txt` (nội dung cắt cụt `"Timestamp: 1479121941.287013"`, mã lỗi `invalid_normal_format`), **`0`** dòng giảm timestamp (`timestamp_decreases = 0`) và **`0`** timestamp trùng trong từng tệp (`B1/inputs/b3_real_tables/anomalies.csv`, `C1/reports/w02_c1_results.md`):

| Tệp nguồn | SHA-256 gốc (`B1 SHA256SUMS.txt` / `B3 manifest`) | Bản ghi đọc | Hợp lệ | Lỗi | Bình thường (`0`) | Tấn công (`1`) | Tỷ lệ Attack | CAN ID duy nhất |
|---|---|---|---|---|---|---|---|---|
| `DoS_dataset.csv` | `09bf3136647b1d846d13c374f26208f06ffeba18369093fc57c8076fc56b795e` | 3.665.771 | 3.665.771 | 0 | 3.078.250 | 587.521 (`dos`) | 16,03% | 27 |
| `Fuzzy_dataset.csv` | `a0e78dff6365a1ad3d314973f1ac5879b57f9b80c40eb07b1e3bbe4aeddaecfe` | 3.838.860 | 3.838.860 | 0 | 3.347.013 | 491.847 (`fuzzy`) | 12,81% | **2.048** |
| `gear_dataset.csv` | `b4eba43605fff337117ff30e13c33f63b56eec3b00927c8bccb31192df3bee23` | 4.443.142 | 4.443.142 | 0 | 3.845.890 | 597.252 (`gear`) | 13,44% | 26 |
| `RPM_dataset.csv` | `6718c6cb0a5fe6bdf0e966a680f1d6d7d79c063d603254d6118c16aaeb74974d` | 4.621.702 | 4.621.702 | 0 | 3.966.805 | 654.897 (`rpm`) | 14,17% | 26 |
| `normal_run_data.txt` | `efbbafbf8e965c0d2f75eb97f1d118d0ae1c4b9f3077a6c4c000a26eb5be97ea` | 988.872 | 988.871 | **1** | 988.871 | 0 (`inferred`) | 0,00% | 27 |
| **Tổng (nguyên trạng)** | — | **17.558.347** | **17.558.346** | **1** | **15.226.829** | **2.331.517** | **13,28%** | — |

### 3.2. Bốn hiện tượng bất thường mang tính cấu trúc quyết định thiết kế A2
1. **Đoạn đuôi trùng lặp `891.068` dòng (`Shared Tail`, `DEC-002`) và 4 đứt gãy thời gian (`> 1,0 s`):** Cả 4 tệp CSV đều có đúng `1` khoảng nhảy thời gian lớn: `22,36 s` (`DoS` tại dòng `2.774.704`), `2.539,48 s` (`Fuzzy`, dòng `2.947.793`), `5.588,13 s` (`gear`, dòng `3.552.075`) và `7.744,93 s` (`RPM`, dòng `3.730.635`). Ngay sau điểm đứt gãy đó, cả 4 tệp đều hội tụ về cùng mốc **`1478200727.419470`** đến **`1478201209.058944`** (`481,64 s`), chia sẻ chính xác **`891.068` khung tin giống hệt nhau từng byte** (`100%` mang nhãn `R` bình thường, `0` bản ghi tấn công). Việc giữ cả 4 bản sao tạo ra `3.564.272` dòng trùng liên tệp (`4 × 891.068`); nếu loại bỏ hoàn toàn cả 4 đoạn đuôi (`DEC-002: exclude`, mặc định của B2/B3), quần thể sạch còn lại là **`13.994.074`** dòng (`B3 manifest.json`); nếu chỉ khử trùng giữ 1 bản sao, tổng cộng còn **`14.885.142`** dòng (`B1 dedup_totals.csv`).
2. **Phân bố `DLC` và tầm quan trọng của `payload_mask`:** Trên toàn bộ `17.558.346` khung hợp lệ, `DLC` chỉ nhận bốn giá trị **`{2, 5, 6, 8}`** (`Fuzzy_dataset.csv` có `34.382` dòng DLC 2, `53.451` dòng DLC 5, `3` dòng DLC 6, và `3.751.024` dòng DLC 8; các tệp tấn công khác gồm DLC 2 và 8; `normal_run_data.txt` gồm DLC 2, 5 và 8). Với khung có `DLC < 8`, file gốc để trống các byte `data_{dlc}..data_7`, buộc A2 phải tách biệt byte `0x00` mang dữ liệu thật với phần đệm ngoài DLC.
3. **Nguy cơ học vẹt `CAN ID` (`Shortcut Learning`):** Thống kê B1 (`attack_id_vs_normal.csv`) chứng minh `DoS` sở hữu `587.521` mẫu tấn công và `0` mẫu bình thường trên đúng ID **`0000`**; `gear` gắn chặt với **`043f`** (`597.252 T / 207.289 R`); `RPM` gắn với **`0316`** (`654.897 T / 216.334 R`); trong khi `Fuzzy` rải trên **`2.048` CAN ID** (khớp không gian 11-bit `[0, 0x7FF]`). Đây là lý do trực tiếp để SGOD duy trì song song mô hình có `CAN ID` và mô hình ablation không có `CAN ID` (`b2_baseline_b_22`).
4. **Giới hạn của mẫu bàn giao B3 (`18` dòng):** B3 trích mẫu phân tầng cân bằng `18` dòng (`3` bản ghi cho mỗi nhóm trong 6 nhóm: `normal_observed`, `normal_inferred`, `dos`, `fuzzy`, `gear`, `rpm`; `seed = 42`, `sample_sha256: 42232f55...`) kèm 5 tệp fixture chuẩn hóa `12` dòng ở B1. Vì mẫu `18` dòng bị nhảy cóc theo tầng và chỉ chứa `DLC ∈ {2, 8}`, **mẫu này chỉ dùng để kiểm tra schema, mã hóa hex và hình thái tensor**, tuyệt đối **không** dùng để đánh giá độ chính xác mô hình hay đặc trưng chuỗi thời gian.

---

## Chương 4. Đặc tả Schema (`0.1.0-mock` & `1.0.0`), Data Dictionary và Tiến hóa Cột

### 4.1. Thực trạng tiến hóa số cột (`5 → 16 → 17 → 18` cột) giữa các nhóm
Rà soát mã nguồn toàn đội cho thấy bốn biến thể định dạng tồn tại song song:
- **Bộ 5 trường của `C3 validator.py` (W2):** `{timestamp, can_id, dlc, payload, label}` (dạng dict trung gian chưa theo chuẩn CSV B1/B2).
- **Bộ 16 cột gốc của `B2` (`SCHEMA_COLS_W01_B2`):** Tuy văn xuôi W1/W2 ghi `"15 cột"`, mã nguồn thực tế có **16 cột**: `timestamp, can_id, dlc, data_0..data_7, flag_raw, label, attack_type, source_file, source_line`.
- **Bộ 17 cột đầu ra của `C1 c1_cleaner.py` (W2):** 16 cột B2 + `label_provenance` (C1 chủ động bỏ `segment_id` do `DEC-005` chưa chốt).
- **Bộ 18 cột của `B1 preprocess.py` & `B3 labeled_sample.csv`:** 16 cột B2 + `label_provenance` + `segment_id`.
- Ngoài ra còn ghi nhận sai khác chuỗi giá trị ở `label_provenance`: B1/B3/C1 xuất **`observed_flag` / `inferred_from_source`**, trong khi tài liệu B2 ghi **`observed` / `inferred`**.

### 4.2. Kiến trúc Dual-Schema trong `src/feature_config.py`
Để không làm gãy bất kỳ thành phần nào đang hoạt động của A3 (`0.1.0-mock`) lẫn B1/B2/B3/C1/C2 (`1.0.0`), `src/feature_config.py` làm nguồn chân lý duy nhất (`Single Source of Truth`) quản lý cả hai chuẩn:

1. **Schema `0.1.0-mock` (`SCHEMA_VERSION = "0.1.0-mock"`, trạng thái `MOCK`):** Định nghĩa 10 cột thô dạng số `("can_id", "dlc", "data_0", ..., "data_7")`, 3 cột loại trừ `("timestamp", "record_id", "source_node")` và cột `label`, phục vụ kiểm thử đơn vị và `demo_pipeline` của A3 (`6` lớp giả lập kiểu `CICIoV2024`: `Benign, DoS, Spoofing-GAS, Spoofing-RPM, Spoofing-SPEED, Spoofing-STEERING_WHEEL`).
2. **Schema `1.0.0` (`INTEGRATION_SCHEMA_VERSION = "1.0.0"`, trạng thái `PROPOSED`):** Hỗ trợ đầy đủ cả bảng `16` cột (`NORMALIZED_BASE_COLUMNS_16`) lẫn `17–18` cột (`NORMALIZED_COLUMNS_18`), đồng thời ánh xạ tự động cả `observed_flag/observed` và `inferred_from_source/inferred`.

### 4.3. Từ điển Dữ liệu Hợp đồng Đầu vào Chuẩn hóa (`RAW_NORMALIZED_SCHEMA_V1_0_0`)

| STT | Tên cột | Vai trò (`role`) | Kiểu thô & Miền giá trị hợp lệ | Chính sách Train vs Inference | Trạng thái |
|---|---|---|---|---|---|
| 1 | `timestamp` | `metadata_excluded` | Số thực/chuỗi thập phân Unix `>= 0` | Chỉ dùng để chia tập/tính `IAT`; **cấm đưa vào `X`** | `VERIFIED` |
| 2 | `can_id` | `feature_source` | Hex string (`"0130"`) hoặc int `[0, 0x1FFFFFFF]` | Bắt buộc ở cả Train & Inference (có trong `hcrl_frame_18`, `b2_baseline_a_23`) | `VERIFIED` *(shortcut risk `DEC-007`)* |
| 3 | `dlc` | `feature_source` | Số nguyên `[0, 8]` (HCRL thực tế: `{2,5,6,8}`) | Bắt buộc ở cả Train & Inference | `VERIFIED` |
| 4–11 | `data_0..data_7` | `feature_source` | Hex 2 ký tự hoặc int `[0, 255]` khi `i < dlc`; rỗng/padding khi `i >= dlc` | Bắt buộc ở cả Train & Inference | `VERIFIED` *(missing within DLC: `IR-06`)* |
| 12 | `flag_raw` | `target_label` | `'R'`, `'T'` hoặc rỗng (`normal_run_data.txt`) | **Cấm tuyệt đối trong `X` và Inference** | `VERIFIED` |
| 13 | `label` | `target_label` | `{0, 1}` hoặc chuỗi nhãn `mock` | Bắt buộc khi Train/Eval; **cấm khi Inference** (`DataLeakageError`) | `VERIFIED` |
| 14 | `attack_type` | `target_label` | `{'normal','dos','fuzzy','gear','rpm'}` | Chỉ dùng cho nhãn Multiclass; **cấm trong `X` & Inference** | `PENDING_APPROVAL` (`DEC-003/D4`) |
| 15 | `source_file` | `metadata_excluded` | Chuỗi tên tệp nguồn | Chỉ dùng làm ranh giới split/window; **cấm vào `X`** | `VERIFIED` |
| 16 | `source_line` | `metadata_excluded` | Số nguyên chỉ số dòng | Chỉ dùng audit định danh quan sát; **cấm vào `X`** | `VERIFIED` |
| 17 | `label_provenance` | `metadata_excluded` | `observed_flag`/`observed` hoặc `inferred_from_source`/`inferred` | Tùy chọn (C1 bỏ `18`); **cấm vào `X`** | `PENDING_APPROVAL` (`B1 D6 / DEC-005`) |
| 18 | `segment_id` | `metadata_excluded` | Số nguyên không âm chỉ số phân đoạn (`gap > 1.0s`) | Tùy chọn (C1 bỏ, A2 tự nội suy nếu thiếu); **cấm vào `X`** | `PENDING_APPROVAL` (`B1 D6 / DEC-005`) |

**Danh sách chặn rò rỉ hợp nhất (`EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS` — 12 cột):** `timestamp, flag_raw, label, attack_type, source_file, source_line, label_provenance, segment_id, record_id, source_node, extra_field, split`. Bất kỳ ma trận `X` nào chứa một trong 12 tên cột này đều bị chặn ngay lập tức bởi `assert_no_label_or_leakage_in_features()` (`DataLeakageError`).

---

## Chương 5. Thiết kế Feature Engineering, Feature Order và Bốn Profile (`10 / 18 / 22 / 23` chiều)

### 5.1. Nguyên tắc bất biến của `FEATURE_ORDER`
Mọi bộ trích xuất, kiểm thử và nạp mô hình đọc thứ tự cột từ `get_feature_spec(profile).feature_order` (`tuple[str, ...]`) trong `src/feature_config.py`. Hàm kiểm định trong `src/schema.py` hỗ trợ hai chế độ:
- `strict_order=True`: Khớp chính xác vị trí `0 .. d - 1`, báo lỗi cụ thể `(index, expected, actual)` qua `FeatureOrderError` nếu phát hiện hoán đổi cột (chỉ số lỗi `NEG_INPUT_STRICT_ORDER`).
- `strict_order=False`: Sau khi xác nhận không thiếu cột (`MissingFeaturesError`), không thừa cột lạ (`ExtraFeaturesError`) và không lọt nhãn/metadata (`DataLeakageError`), đường ống chủ động căn chỉnh lại đúng thứ tự `FEATURE_ORDER`, bảo đảm **độc lập hoàn toàn với thứ tự cột CSV hoặc thứ tự key Python dict**.

### 5.2. Định nghĩa chính xác 4 Feature Profiles đang hỗ trợ

1. **`mock_10` (`0.1.0-mock`, $d = 10$):** `("can_id", "dlc", "data_0", ..., "data_7")`.
2. **`hcrl_frame_18` (`1.0.0`, $d = 18$ — khuyến nghị baseline không phụ thuộc thời gian):**
   `("can_id_int", "dlc", "data_0", ..., "data_7", "payload_mask_0", ..., "payload_mask_7")`.
3. **`b2_baseline_a_23` (`1.0.0`, $d = 23$ — đầy đủ khung + thời gian + CAN ID, `PENDING DEC-007`):**
   18 đặc trưng của `hcrl_frame_18` + 5 đặc trưng thời gian nhân quả: `("inter_arrival_time", "global_iat", "can_id_freq_1s", "rolling_mean_iat", "rolling_std_iat")`.
4. **`b2_baseline_b_22` (`1.0.0`, $d = 22$ — bỏ `can_id_int` chống shortcut learning, `PENDING DEC-007` & `A4 DF-2`):**
   `("dlc", "data_0", ..., "data_7", "payload_mask_0", ..., "payload_mask_7", "inter_arrival_time", "global_iat", "can_id_freq_1s", "rolling_mean_iat", "rolling_std_iat")`.

### 5.3. Giải mã `CAN ID`, `Payload Hex/Decimal` và Xung đột `IR-06` (`NaN->0, mask=1`)
Qua rà soát mã nguồn `B2`, A2 phát hiện trong `B2/scripts/w02_b2/feature_extraction.py` hàm `extract_frame_features()` gọi `pd.to_numeric(df[col], errors="coerce")` trực tiếp trên các cột byte hex 2 ký tự (như `"fe"`, `"ab"`, `"68"`), dẫn tới hai lỗi âm thầm nghiêm trọng: `"ab"` biến thành `NaN -> 0.0`, còn `"68"` bị đọc thành `68` thập phân thay vì `0x68 = 104`. A2 xử lý triệt để tại `src/adapter.py`:

- **Hợp đồng `CAN ID` (`parse_can_id_value`, `encode_can_id_fixed_domain`, `encode_can_id_bit_vector`):** Bảo toàn chuỗi hex có số `0` đầu (`"0000"`, `"0130"`), phân loại `standard_11bit` (`[0, 2047]`) vs `extended_29bit` (`[0, 536870911]`), cấm tuyệt đối chia CAN ID 29-bit cho `2047.0` (tránh tràn $> 1{,}0$), và cung cấp 3 chế độ chuẩn hóa miền cố định (`"type_separated"` kèm cờ `is_extended`, `"domain_29bit"`, `"domain_11bit_strict"`) hoặc `bit_vector` (`11`/`29` bit `float32`).
- **Hợp đồng `Payload` (`payload_encoding="auto"|"hex"|"decimal"`, `strict_encoding=True`):** Chặn đoán mù trên lô toàn chuỗi 2 chữ số `00..99` và chặn trộn lẫn hex với thập phân trong cùng batch (`AdapterParseError`). Phân biệt rõ byte `0x00` nằm trong DLC (`data_i = 0.0`, `payload_mask_i = 1`) với padding ngoài DLC (`i >= dlc`, `data_i = 0.0`, `payload_mask_i = 0`), đồng thời từ chối bản ghi có giá trị khác `0` nằm ngoài DLC.
- **Giải quyết xung đột `IR-06` với `B2 feature_extraction_spec_v1.md §6.2`:** Khi một byte *bên trong* cửa sổ DLC (`i < dlc`) bị khuyết trong dữ liệu đầu vào, tài liệu B2 §6.2 mô tả điền `0.0` và đặt `payload_mask_i = 1` (làm mô hình tưởng đó là giá trị `0x00` hợp lệ). Ngược lại, A2 (`within_dlc_missing_policy="reject"` mặc định, theo đúng `A1 W02` & `B2 preprocessing_demo.py validate_row()`) **từ chối ngay bản ghi lỗi** (`AdapterParseError`), hoặc ở chế độ tùy chọn `"mark_missing"` giữ `np.nan` kết hợp `payload_mask_i = 0` và mặt nạ phụ `AdaptedBatch.missing_within_dlc_mask` để `SimpleImputer` xử lý sạch trên tập Train.

### 5.4. Năm đặc trưng thời gian nhân quả (`Causal Temporal Features`)
Trong `compute_causal_temporal_features()` (`src/adapter.py`), toàn bộ phép tính chỉ sử dụng khung hiện tại và quá khứ ($t' \le t$) trong cùng biên liên tục (`source_file`, `split`, `segment_id` và `0 <= delta_t <= 1.0s`):
- `global_iat`: $\Delta t_{\text{global}}(k) = t_k - t_{k-1}$ giữa hai khung liên tiếp bất kỳ cùng phân đoạn.
- `inter_arrival_time`: $\Delta t_{\text{id}}(k)$ giữa hai khung liên tiếp có **cùng `can_id`** trong cùng phân đoạn (mặc định là `NaN` ở lần xuất hiện đầu tiên mỗi ID hoặc sau mỗi gap $> 1{,}0\text{ s}$).
- `can_id_freq_1s`: Số khung cùng `can_id` trong cửa sổ nhân quả $(t_k - 1{,}0\text{ s},\, t_k]$ cùng phân đoạn (bằng `1.0` ngay tại mốc reset).
- `rolling_mean_iat` & `rolling_std_iat`: Trung bình và độ lệch chuẩn trượt trên tối đa `10` giá trị `inter_arrival_time` gần nhất của cùng `can_id` (`min_periods=1`; `rolling_std_iat` là `NaN` khi chưa đủ 2 quan sát). Cả hai kích thước cửa sổ (`1.0 s` và `10` khung) được giữ tường minh ở trạng thái `PENDING APPROVAL` (`DEC-009` / B2 §5).

---

## Chương 6. Đặc tả Input Tensor 2D/3D, Target Contract và Ràng buộc Mô hình/Tầng Biên

### 6.1. Quy chuẩn hình thái Input Tensor (`src/tensor_validation.py`)
Nhằm tương thích đa dạng kiến trúc đang được SGOD cân nhắc (`D-02`: `MLP`, `1D-CNN`, `LSTM`, `Hybrid CNN-BiLSTM`), `validate_feature_tensor()` nhận tham số chiều động `n_features = spec.n_features` (`10`, `18`, `22`, hoặc `23`) mà không khóa cứng $d = 10$:

1. **Tensor chuẩn nền tảng dạng 2D (Tabular/Frame/1D-Conv trên vector đặc trưng):** Kích thước **`(B, d)`** với $B \ge 1$, kiểu dữ liệu bắt buộc `numpy.float32`, toàn bộ phần tử hữu hạn (`finite_ok == True`, không `NaN`/`±Inf`, kiểm tra variance tránh suy biến hằng). Mẫu đơn lẻ dùng `(1, d)` hoặc `(d,)` trước khi bọc batch.
2. **Tensor chuỗi 3D tùy chọn (`OPEN` cho mô hình tuần tự):** Kích thước **`(B_seq, L, d)`**, kiểu `numpy.float32`, chỉ được phép kích hoạt khi `allow_3d=True` và `expected_seq_len=L`. Hàm `build_causal_3d_sequences()` bảo đảm hai điều kiện bất biến: (i) chỉ bước `L` khung liên tiếp mà **không vượt qua** ranh giới `source_file`, `split`, `segment_id` hay `delta_t > gap_seconds` (`1.0 s`), và (ii) nhãn chuỗi lấy tại bước cuối cửa sổ `t` (tuyệt đối nhân quả, không look-ahead). Trên dữ liệu tổng hợp `3 × 25` khung Train (`L=4`), kiểm định thực tế chặn đứng **`6` cửa sổ vượt biên nguồn**, xuất sạch **`66` chuỗi `(66, 4, 22)`** thay vì `72` chuỗi rò rỉ nếu trượt thô.
3. **Tensor nhãn `y` và hợp đồng Logits (`validate_model_output_contract()`):**
   - `y` là tensor 1D `(B,)` kiểu `numpy.int64`, phần tử nằm trọn trong $[0, C - 1]$ (`C = 2` cho Binary; `C = 5` cho HCRL Multiclass `{normal: 0, dos: 1, fuzzy: 2, gear: 3, rpm: 4}`, hoặc `C = 6` cho `0.1.0-mock`).
   - Logits đầu ra mô hình Binary hợp lệ dạng `(B,)`, `(B, 1)` (`BCEWithLogitsLoss`) hoặc `(B, 2)` (`CrossEntropyLoss`); Multiclass yêu cầu `(B, C)` hữu hạn.

### 6.2. Đối chiếu `(16, 12)` của `A4` và `W=10` của `A1-01`
Rà soát liên nhóm cho thấy `A1-01 V1.3` (`FS-01`) nhắc cửa sổ `W = 10` và lộ trình `MLP -> Hybrid CNN-BiLSTM`, trong khi `A4 v0.5` (`DF-2`) viết ví dụ tensor `(16, 12)` cho `1D-CNN` và tự ghi chú đây mới là hình thái minh họa chưa đối chiếu với pipeline thật (`[A4 v0.5]` mục `5.3`; `[A1 W02]` mục `8`). A2 xác nhận chính thức: **(i)** không có cấu hình 12 đặc trưng nào trong hợp đồng B1/B2/A2 hiện tại (`10`, `18`, `22`, `23`), và **(ii)** `A2` tách rời khâu tạo tensor `(B, d)` / `(B_seq, L, d)` khỏi việc áp đặt kiến trúc mô hình để nhóm triển khai `D-02` chọn `L` (`10`, `16` hay khác) qua tham số `seq_len` khi chốt `D-02`.

---

## Chương 7. Tiền xử lý Chống Data Leakage, Purged Temporal Split và Chuẩn hóa FL Non-IID

### 7.1. Quy trình *Split-First* và `purged_temporal_split` (`INP-05`)
Nhằm khắc phục triệt để lỗi fit scaler trên toàn bộ tập dữ liệu của `[R01]` và lỗi nghịch đảo thời gian của chính sách shared-tail cũ ở Tuần 1, `run_integrated_v1_pipeline()` (`src/preprocessing.py`) thực thi chặt chẽ 6 bước:

```text
[1] Validate Schema/Dtype & Loại 12 cột Leakage/Metadata
 -> [2] Giải mã chuẩn CAN ID + Payload Hex/Dec (reject missing trong DLC) & Ánh xạ nhãn y
 -> [3] Sắp xếp số học theo timestamp trong từng source_file + Áp dụng shared_tail_policy
 -> [4] Purged Temporal Split (70% Train | Purge Gap 1% | 15% Val | Purge Gap 1% | 15% Test)
 -> [5] Tính Temporal Features có reset tại biên & Fit SimpleImputer(median) + Scaler CHỈ TRÊN X_train
 -> [6] Audit Leakage 7 chiều + Kiểm định Tensor (float32/int64) -> Đóng gói Artifact + SHA-256
```

Với mỗi nguồn `source_file` còn lại sau xử lý shared tail (`shared_tail_policy ∈ {"exclude", "isolate", "keep"}`), thời khoảng hoạt động $\Delta T = t_{\max} - t_{\min}$ được dùng tính độ rộng vùng thanh lọc `gap = gap_frac * (t_max - t_min)` (`gap_frac = 0.01`, tỷ lệ `0.70 / 0.15 / 0.15`): các mẫu rơi vào dải $t_{\text{cut}} \pm \frac{\text{gap}}{2}$ tại hai ranh giới `Train/Val` và `Val/Test` bị gắn cờ `"purged"` và loại hoàn toàn khỏi đánh giá. Trong kiểm thử `verify_purge_gap_coverage()` (`INP-05`), mỗi nguồn tổng hợp đạt $\min(\Delta_{\text{train-val}}, \Delta_{\text{val-test}}) \approx 3{,}361\text{ s} > \Delta_{\text{window}} = 1{,}0\text{ s}$, chứng minh **0 cửa sổ nhân quả hay rolling nào chạm xuyên ranh giới tập dữ liệu**.

### 7.2. Kiểm toán Rò rỉ 7 chiều (`audit_pipeline_leakage` trong `src/leakage_audit.py`)
Hàm `audit_pipeline_leakage()` kiểm định đồng thời bảy bề mặt tấn công rò rỉ dữ liệu:
1. Cấm tuyệt đối 12 cột định danh/nhãn lọt vào `X`.
2. Cấm `shared tail` rò vào `train/val/test` khi `shared_tail_policy ∈ {"exclude", "isolate"}`.
3. Kiểm tra giao tập định danh quan sát `(source_file, source_line)` giữa `Train`, `Val`, `Test` phải bằng `0`.
4. Kiểm tra giao khóa `(timestamp, can_id, dlc, payload)` giữa các tập bằng `0`, đồng thời **ghi nhận tách bạch tỷ lệ trùng payload nội dung thuần (`feature_row_overlap`) là hành vi bình thường của ECU CAN định kỳ** (`keep`).
5. Bảo toàn thứ tự thời gian từng nguồn (`max_ts(Train) < min_ts(Val)` và `max_ts(Val) < min_ts(Test)`).
6. Xác nhận `scaler.n_samples_seen_ == len(X_train)` (không rò `Val/Test`).
7. Xác nhận mọi cửa sổ 3D (`3D window boundary audit`) được reset tại biên `split`, `source_file`, `segment_id` và `gap > 1.0s`.

### 7.3. Giải phẫu bất thường `72 NaN` tại `C2 W2` và chính sách `SimpleImputer` của A2
Khi đối chiếu trực tiếp kết quả chạy `C2 v0.3.0` (`src/c2_week2.py`) trên mẫu 18 dòng `labeled_sample.csv` của B3 cho hai profile thời gian (`b2_baseline_a_23` và `b2_baseline_b_22`), cả B1/A1 và A2 đều ghi nhận `nan_inf_before_fill: 72`. Re-audit xác định chính xác căn nguyên toán học: do 18 dòng B3 là mẫu phân tầng rải rác trên 5 tệp với khoảng cách thời gian giữa các hàng $\gg 1{,}0\text{ s}$, bộ tách đoạn `segment_utils.py` reset cả 18/18 hàng thành biên đoạn mới, làm cả `4` cột có trạng thái NaN khi reset (`inter_arrival_time`, `global_iat`, `rolling_mean_iat`, `rolling_std_iat`) cho $18 \times 4 = \mathbf{72}$ ô `NaN` (`can_id_freq_1s` được đặt về `1.0`).

Tuy nhiên, cách `C2` tạm thời dùng `.fillna(0.0)` toàn cục trên `X.npy` (lại xuất `features_with_label.csv` *trước* `fillna(0)` gây lệch file) tiềm ẩn hai rủi ro nghiêm trọng nếu mang lên dữ liệu thật: (i) đồng nhất việc "chưa có lịch sử trước" thành `IAT = 0.0 s` — trùng khít với chữ ký cực trị của tấn công `DoS`, và (ii) bỏ qua bước fit `Imputer` và `Scaler` trên Train. Trong **A2 (`src/preprocessing.py`)**, các ô `NaN` ở khung đầu đoạn của `X_train`, `X_val`, `X_test` được nội suy bằng **`SimpleImputer(strategy="median")` chỉ fit trên `X_train`** trước khi đi qua `Scaler`, bảo đảm cả tính hữu hạn $100\%$ (`nan=0, ±inf=0`) lẫn không đánh tráo khung đầu đoạn thành gói `DoS` giả (`IAT = 0`).

### 7.4. Đối chiếu Chiến lược Chuẩn hóa trong Federated Learning Non-IID (`OPEN`)
Sự bất đồng chính giữa `A3 v0.5` (khuyến nghị `Fixed Protocol Scaling`) và `A2` mặc định tập trung (`StandardScaler`) xuất phát từ yêu cầu bất biến giữa môi trường `B0 (Centralized)` và `B1 (Non-IID FL)`:

| Chiến lược chuẩn hóa | Công thức & Phạm vi áp dụng | Hành vi trong FL Non-IID (`α = 0.5`) | Rò rỉ & Nhất quán Train–Inference | Đề xuất áp dụng SGOD (`OPEN`) |
|---|---|---|---|---|
| **1. Fixed-Domain / Fixed Protocol Scaling** *(A3 v0.5 khuyến nghị cho `B0/B1`; A2 hỗ trợ ID `11/29-bit`)* | `data_i / 255.0`, `dlc / 8.0`, `can_id` qua `encode_can_id_fixed_domain` (`11-bit/2047` hoặc `29-bit/536870911`). | **Bất biến tuyệt đối:** không phụ thuộc phân phối client; cùng khung CAN luôn ra cùng vector tại mọi xe. | **Zero communication, Leakage = 0**, đồng nhất $100\%$ mà không cần broadcast scaler. | **Tốt nhất cho `hcrl_frame_18`**; nhược điểm: không chuẩn hóa được `IAT`/`freq_1s` vì thiếu cận trên vật lý cứng. |
| **2. Centralized Train Scaler** *(mặc định `A2` cho benchmark tập trung)* | `StandardScaler` ($\mu, \sigma$) hoặc `MinMaxScaler` fit **duy nhất trên `X_train`**. | Dễ lệch nếu tập train cục bộ hoặc client mẫu không đại diện toàn bộ tập phân phối non-IID. | An toàn khi dùng `split-first` ở `B0`; tuyệt đối **không** dùng `local scaler` riêng ở mỗi client trong FL `B1`. | Dùng cho `B0 – Centralized` và kiểm định đơn nút trên `b2_baseline_a_23` / `b2_baseline_b_22`. |
| **3. Federated Mean / Variance Aggregation** *(Phương án dự phòng `A2/A3`)* | Mỗi client gửi $(\sum x_k, \sum x_k^2, n_k)$ tính trên tập `Train` cục bộ ở vòng khởi tạo để Server tổng hợp $(\mu_{\text{global}}, \sigma_{\text{global}})$. | **Thích ứng tốt nhất** phân phối thực của toàn hệ thống Non-IID cho các đặc trưng temporal không chặn trên. | Cần bảo mật kênh tổng hợp thống kê & phát broadcast vector cố định cho `Val/Test/Inference`. | **Khuyến nghị nếu dùng profile temporal `22/23` chiều trên mô hình `B1/B2 FL`**. |

---

## Chương 8. Phân tích và Đề xuất Bài toán Binary vs Multiclass cho CAN Bus FL-IDS

Cùng từ một pipeline tiền xử lý (`LabelMapper` trong `src/label_mapping.py`, cấm âm thầm coerce hoặc drop nhãn lạ ngoài danh sách), A2 chuẩn hóa đầu ra hỗ trợ cả hai chế độ bài toán, đồng bộ hoàn toàn với giao thức đánh giá `A3 v0.5`:

### 8.1. Công thức hóa toán học & Quy ước nhãn chính thức
1. **Binary Classification (`0 = Benign/Normal`, `1 = Attack`):** Gộp toàn bộ các họ tấn công về lớp dương `1`, tối ưu hàm mất mát Binary Cross-Entropy có trọng số $w_{\text{pos}}$ trên phân phối train:

$$\mathcal{L}_{\text{bin}} = -\frac{1}{N}\sum_{i=1}^{N} \left[ w_{\text{pos}} \, y_i \log \sigma(\hat{z}_i) + (1 - y_i)\log(1 - \sigma(\hat{z}_i)) \right]$$

2. **Multiclass Classification (`0 = Benign/Normal`, `1..C-1 = Từng kiểu tấn công`):** Với `Schema 1.0.0` (`HCRL`), ánh xạ chuẩn 5 lớp từ `attack_type` gồm `{"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4}` ($C = 5$); với `0.1.0-mock`, dùng 6 lớp kiểu `CICIoV2024` ($C = 6$). Hàm mất mát Categorical Cross-Entropy với trọng số lớp $w_c$:

$$\mathcal{L}_{\text{mc}} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c=0}^{C-1} w_c \, \mathbb{I}(y_i = c) \log \hat{p}_{i,c}$$

   Khi đối chiếu trực tiếp phát hiện xâm nhập giữa hai chế độ trên cùng một tập `Test` (yêu cầu `A3 v0.5 §5`), mô hình Multiclass quy đổi về xác suất tấn công nhị phân qua $P(\text{Attack}) = 1 - P(\text{Benign})$.

### 8.2. So sánh đa tiêu chí & Khuyến nghị phối hợp với `A3`

| Tiêu chí | Binary Classification (`C = 2`) | Multiclass Classification (`C = 5` HCRL / `C = 6` CICIoV) |
|---|---|---|
| **Mức độ ngữ nghĩa cảnh báo** | Chỉ phân biệt bất thường vs bình thường; không tách được `DoS` khỏi `Spoofing/Fuzzy`. | Định danh cụ thể kiểu tấn công -> hỗ trợ phản ứng & kiểm toán an toàn xe. |
| **Ảnh hưởng mất cân bằng & Non-IID** | Ổn định cao khi chia client Dirichlet (`α = 0.5`); hầu như mọi client vẫn có cả nhãn `0` và `1`. | Nhạy cảm mạnh *client drift*: nếu một client thiếu một lớp (như demo `A3` ghi nhận Client 1 & 4 có `0` mẫu Benign), cập nhật cục bộ dễ kéo lệch ranh giới. |
| **Chính sách cân bằng lớp (`A3`)** | Dùng `weighted_loss` bảo toàn $n_k$; cấm oversample cục bộ tại client. | Dùng `weighted_loss_preserve_raw_nk`; ưu tiên chọn checkpoint theo **`macro_f1`** (`tie-breaker: validation_loss`), từ chối checkpoint nếu thiếu lớp trong tập đánh giá. |
| **Chỉ số bắt buộc (`A3/A4`)** | Recall (`Attack`), `Benign FPR`, $F_1$, PR-AUC, ROC-AUC. | `Macro-F1`, `Per-class F1/Recall`, Ma trận nhầm lẫn $C \times C$, `Benign FPR` (`Target OPEN < 1%` theo `A4`). |

**Đề xuất A2 (`PROPOSED / DEC-003 OPEN`):** Duy trì **Multiclass (`C = 5` trên HCRL)** làm hướng chính để đạt mục tiêu phát hiện đa loại tấn công, đồng thời giữ **Binary** làm **baseline đối chiếu bắt buộc** trong pha đánh giá `B0 vs B1`. Không chốt cứng một chế độ duy nhất khi các thí nghiệm Non-IID trên dữ liệu HCRL thật chưa chạy.

---

## Chương 9. Đối chiếu Tích hợp Liên nhóm (`G1–G6`) và 9 Mâu thuẫn Kỹ thuật Cần Giải quyết

Rà soát toàn bộ hồ sơ `A1, A3, A4, B1, B2, B3, C1, C2, C3, C4` phát hiện chín xung đột kỹ thuật thực sự cần được xử lý rõ ràng trong giai đoạn hoàn thiện:

| # | Xung đột / Khoảng trống liên nhóm | Bằng chứng cụ thể phát hiện trong workspace | Cách A2 xử lý & Khuyến nghị đóng |
|---|---|---|---|
| **1** | **Dataset chính (`D-01`):** `CICIoV2024` (`A1-01/A4`) vs `HCRL` (`B1..C4`) | `A1-01` thiết kế `FS-01` hướng `CICIoV2024`; toàn bộ `B1–B3, C1–C4` lập trình & chạy thật trên `HCRL`. | A2 duy trì `mock_10` (`0.1.0-mock`) song song `Schema 1.0.0` (`HCRL`), giữ `D-01 = OPEN`. |
| **2** | **R01 lỗi tên tập & Leakage Algorithm 1** | `R01` PDF tự viết nhầm `"CICIoT2024"` tại Abstract (tr. 2) & Data Avail. (tr. 50) dù dùng `CICIoV2024`; Alg. 1 scale/upsample toàn bộ $D$ trước split. | A2 phản biện rõ trong Chương 2; thực thi `split-first` & train-only imputer/scaler. |
| **3** | **Sai lệch số cột (`5 vs 15/16 vs 17 vs 18`)** | C3 dùng dict 5 trường; B2 văn xuôi ghi "15" dù list `SCHEMA_COLS` 16 cột; C1 xuất 17 cột (bỏ `segment_id`); B1/B3/C4 đòi 18 cột (`C4 smoke_test.py` sẽ FAIL trên C1). | A2 chấp nhận cả 16–18 cột, tự nội suy `segment_id` khi thiếu; khuyến nghị `C4` đồng bộ 17/18 cột và `C1/B3` chốt `D6`. |
| **4** | **Chính sách Shared Tail `891.068` (`DEC-002`)** | B2/B3 chuyển mặc định `exclude` (`13.994.074` dòng); C1 giữ toàn bộ (`17.558.346`); C4 cấm shared tail trong sample; `DEC-002` vẫn pending. | A2 tham số hóa `shared_tail_policy` (`exclude`/`isolate`/`keep`); chờ Mentor chốt `DEC-002`. |
| **5** | **Byte thiếu trong DLC (`IR-06`) & `72 NaN` ở C2** | B2 §6.2 ghi `NaN->0, mask=1`, `feature_extraction.py` có bug `pd.to_numeric()` đọc hex; C2 `v0.3.0` tạm `fillna(0)` trên `72` NaN (`X.npy` lệch `CSV`). | A2 giải mã hex chuẩn, mặc định `reject` missing trong DLC (`IR-06`), dùng train-only `SimpleImputer(median)`, và bắt lỗi C2 qua `--c1-c2-output`. |
| **6** | **Chuẩn hóa CAN ID & FL Non-IID** | `B2` giữ `can_id_int` thô dễ shortcut (`0000/043f/0316`); `A3` đề xuất `Fixed Protocol Scaling`; `C2` chưa có scaler; `A4` đòi ablation `no_can_id`. | A2 cung cấp `b2_baseline_b_22`, `encode_can_id_fixed_domain` (`type_separated`) & `bit_vector`, chờ A1/A3 chốt. |
| **7** | **Hình thái Tensor & Mô hình (`D-02`)** | `A1-01` ghi `W=10` & `MLP -> CNN-BiLSTM`; `A4` ghi `(16, 12)` cho `1D-CNN`; `A2` dùng `10/18/22/23`. | A2 tham số hóa động `n_features` & `seq_len`; A1 V2 đã xác nhận `(16,12)` chỉ là minh họa. |
| **8** | **Kiểm chứng Integrity `C3` & Băm `CRLF/LF`** | C3 W2 `validator.py` thiếu `SHA-256` & kiểm CSV 16–18 cột; C3 W1 thiếu `dataSize` & xung đột commit-before-aggregate với A1; C2 băm sau chuẩn hóa `LF->CRLF` trong khi B3/C1/C4 băm raw bytes. | A2 ghi `array_sha256` độc lập cho từng tensor `.npz`; tách bạch `hash verification` với chống poisoning; chờ `C1–C4` khóa chuẩn serialize. |
| **9** | **Đóng gói `C4 Dockerfile` (`3.9` vs `3.10+`) & File Case** | `C4 Dockerfile` dùng `python:3.9-slim`, nhưng C1/C2/A2 dùng cú pháp Python `>= 3.10` (`str \| Path`); `C4 smoke_test.py` check `dos_dataset.csv` chữ thường dễ lỗi trên Linux container. | Ghi nhận là điều kiện tiên quyết cần sửa ở C4 trước khi hợp nhất repo `GĐ1-04`. |

---

## Chương 10. Kiến trúc Mô-đun Phần mềm A2 và Cơ chế Nhất quán Training–Inference

Toàn bộ đặc tả A2 được hiện thực hóa thành 9 mô-đun Python chuẩn hóa trong `A2_IDS_INPUT_SPEC/src/`:

1. **[src/feature_config.py](src/feature_config.py):** Định nghĩa `SCHEMA_VERSION = "0.1.0-mock"`, `INTEGRATION_SCHEMA_VERSION = "1.0.0"`, `NORMALIZED_BASE_COLUMNS_16`, `NORMALIZED_COLUMNS_18`, `EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS` (12 cột), `HCRL_SHARED_TAIL_TS_START`/`END`, và `FeatureSpec` cho 4 profile (`mock_10`, `hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`).
2. **[src/adapter.py](src/adapter.py):** Chuyển đổi dữ liệu B1/B2/B3/C1 (`adapt_normalized_to_features`, `stream_normalized_csv`), giải mã CAN ID `11/29-bit`, mã hóa `encode_can_id_fixed_domain` & `encode_can_id_bit_vector`, parse payload `hex/decimal/auto` với `within_dlc_missing_policy`, chuẩn hóa `label_provenance`, và tính 5 đặc trưng thời gian nhân quả qua `StreamingTemporalState`.
3. **[src/schema.py](src/schema.py):** Kiểm định chặt chẽ thiếu/dư cột, `strict_order`, kiểu nguyên/thực, biên giá trị (`dlc ∈ [0,8]`, byte `[0,255]`), `validate_normalized_input_dataframe()` và `assert_no_label_or_leakage_in_features()`.
4. **[src/label_mapping.py](src/label_mapping.py):** Ánh xạ hai chiều Binary/Multiclass cho cả `0.1.0-mock` và `HCRL` (`LabelMapper.for_hcrl()`), ném `InvalidLabelError` khi gặp nhãn lạ.
5. **[src/preprocessing.py](src/preprocessing.py):** Thực thi `IDSPreprocessingPipeline` (`fit_transform_split`, `transform_single`, `transform_batch`, `save/load` với `.joblib` + `.meta.json` kiểm tra `ArtifactCompatibilityError`), `purged_temporal_split()`, `run_integrated_v1_pipeline()` (sắp xếp `timestamp` theo giá trị số tránh lỗi từ điển `"10.0" < "5.0"`), và `stream_transform_normalized_csv()`.
6. **[src/leakage_audit.py](src/leakage_audit.py):** Thực hiện `audit_pipeline_leakage()` 7 chiều.
7. **[src/tensor_validation.py](src/tensor_validation.py):** Thực hiện `validate_feature_tensor()`, `validate_label_tensor()`, `validate_tensor_pair()`, `validate_model_output_contract()`, và `build_causal_3d_sequences()`.
8. **[src/sanity_check.py](src/sanity_check.py) (`SANITY_CHECK_VERSION = "1.1.1-sanity"`):** Cổng kiểm chứng tự động toàn diện kết nối cả hai pipeline, sinh artifact `.npz` + `.meta.json` kèm `compute_array_sha256()`, chạy kiểm định `verify_purge_gap_coverage()` (`INP-05`), `verify_saved_npz_artifact()`, `run_reproducibility_check()`, và `verify_external_tensor_source()` cho `--c1-c2-output`. Ở bản `1.1.1-sanity`, ba bản vá kiểm soát đã được tích hợp và kiểm chứng hồi quy:
   - **`M-01` (Phân biệt G1 vs `mock_10` khi auto-detect):** Khi `--profile` bị bỏ trống trên CSV G2 hoặc G1, giữ thứ tự ưu tiên `b2_baseline_a_23 -> b2_baseline_b_22 -> hcrl_frame_18`, và chỉ phân nhánh G1->`hcrl_frame_18` khi bảng có bộ 10 cột khung CAN *cùng* ít nhất một cột metadata thực sự của G1 (`flag_raw`, `attack_type`, `source_file`, `source_line`, `label_provenance`, `segment_id`); CSV chỉ có 10 cột `can_id, dlc, data_0..7` thuần sẽ định tuyến đúng về `mock_10`.
   - **`M-02` (Bảo vệ chuẩn hóa `timestamp` trên CSV G1):** Chuẩn hóa các token rỗng/NA sang `np.nan` trong cột `timestamp` chỉ chạy khi đầu vào là `.csv` và có cột `timestamp`, trước khi truyền vào `validate_normalized_input_dataframe()`.
   - **`M-03` (Bắt `NaN` chuỗi trong CSV G2 của C2):** Chuyển đổi an toàn các chuỗi `"na"`, `"nan"`, `"null"`, `"none"`, chuỗi rỗng trong cột đặc trưng CSV G2 sang `np.nan` trước `pd.to_numeric(..., errors="coerce")` để không bỏ sót cảnh báo hữu hạn (`IR-07`).
9. **[src/mock_data.py](src/mock_data.py) & [src/eda.py](src/eda.py):** Sinh tập `MOCK` tái lập (`seed=42`) và trực quan hóa kiểm thử công cụ EDA.

---

## Chương 11. Phương pháp Kiểm thử, Tổng hợp Bằng chứng Thực chạy (`77/77 pytest` & `89/0/2`)

### 11.1. Môi trường thực thi và lịch sử kiểm định đã xác minh
Toàn bộ kiểm thử gần nhất của phiên bản **`1.1.1-sanity`** được thực thi trực tiếp trên máy cục bộ Windows (`Windows-11-10.0.26300-SP0`), `Python 3.13.9`, `pytest 8.4.2`, `numpy 2.3.5`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `joblib 1.5.2` (thời điểm ghi log UTC `2026-12-01T17:55:51+00:00`, tức `00:55–00:58 (+07:00) 02/12/2026` qua `pack_a2_handover.ps1`). Bản đối chiếu trước đó `v1.2` (`26/11/2026`) đạt `60/60 passed in 5.27s` được lưu tại `outputs/test_evidence/pytest_results.txt` *(hồ sơ lịch sử tại workspace)*.

### 11.2. Kết quả toàn bộ 9 tệp kiểm thử tự động (`77/77 PASSED` trong `41.25s`)
Bằng chứng log đầy đủ lưu tại [outputs/sanity_check/pytest_full_suite.txt](outputs/sanity_check/pytest_full_suite.txt) và [outputs/sanity_check/pytest_sanity_check.txt](outputs/sanity_check/pytest_sanity_check.txt):

| Tệp kiểm thử | Số test | Trọng tâm kịch bản hợp lệ & bẫy lỗi đã xác minh | Kết quả thực chạy |
|---|---|---|---|
| `tests/test_can_id_payload_contract.py` | 6 | CAN ID `11/29-bit` hex/dec/leading zero; `encode_can_id_fixed_domain` & `bit_vector`; hợp đồng `payload_encoding` (`hex`/`decimal`/`auto`); byte `0x00` thật vs padding vs `within_dlc_missing_policy`. | **6/6 PASSED** |
| `tests/test_feature_order.py` | 7 | Single source `0.1.0-mock`; `strict_order` bắt hoán đổi; thiếu/dư cột; bất biến đảo cột CSV & đảo key dict; cấm `label` trong feature. | **7/7 PASSED** |
| `tests/test_label_mapping.py` | 4 | Mapping Binary `{0,1}` và Multiclass `{0..5}`; từ chối nhãn lạ và `None`/`NaN`. | **4/4 PASSED** |
| `tests/test_leakage_audit_v1.py` | 4 | Cô lập shared tail (`exclude`/`isolate`); bắt forbidden cols/overlap/nghịch đảo thời gian; giữ lặp ECU hợp lệ; `seed=42` & 0 cửa sổ 3D vượt biên. | **4/4 PASSED** |
| `tests/test_preprocessing.py` | 6 | Pipeline Multiclass, `scaler.n_samples_seen_ == len(X_train)`, khớp 100% `transform_single`/`transform_batch`, chặn `label` inference, chặn lệch artifact. | **6/6 PASSED** |
| `tests/test_schema.py` | 10 | Dataset rỗng, thiếu/dư cột, chuỗi lỗi ở cột số, số thực ở cột nguyên (`dlc=3.5`), `NaN`, vượt ngưỡng, rò rỉ nhãn/metadata. | **10/10 PASSED** |
| `tests/test_schema_v1_integration.py` | 9 | Profiles `18/22/23`, sửa bug parse hex `"fe"->254` & `"10"->16`, sort số học `timestamp` chuỗi, reject byte khác 0 ngoài DLC, streaming CSV & đọc trực tiếp **5 tệp fixture chuẩn hóa B1 (`12` dòng)**. | **9/9 PASSED** |
| `tests/test_tensor_validation.py` | 14 | 1D/2D/3D validation, từ chối 3D khi tắt sequence mode, sai shape/dtype/`NaN`/bounds, chiều $d$ động (`10, 18, 22, 23`), `build_causal_3d_sequences()`, `validate_model_output_contract()`. | **14/14 PASSED** |
| `tests/test_input_tensor_sanity_check.py` | **17** | Nhóm A–E Sanity Check (`mock_10`, `Schema 1.0.0`, B1 fixture `12` dòng); negative probes; corruption `.npz`/meta; boundary `batch_size`; `INP-05` purge gap coverage; `IR-07` bắt lỗi `72 NaN/Inf` của đầu ra C1/C2; hồi quy `M-01/M-02/M-03`; reproducibility & CWD independence. | **17/17 PASSED** *(36.95s)* |
| **TỔNG HỢP SUITE A2 (`v1.1.1-sanity`)** | **77** | **Toàn bộ 9 mô-đun test A2** (`0 failed, 0 skipped`) | **77/77 PASSED (`41.25s`)** |

### 11.3. Chi tiết Sanity Check CLI (`89 PASS / 0 FAIL / 2 SKIP`), Verify `.npz` & Reproducibility
Log [sanity_check_summary.json](outputs/sanity_check/sanity_check_summary.json) (`1.1.1-sanity`) ghi nhận **`total = 91 | PASS = 89 | FAIL = 0 | SKIP = 2`** (`overall_status = "PASS"`, `exit_code = 0`):

| Nguồn dữ liệu / Nhóm kiểm tra | Số mục | Kết quả | Chi tiết định lượng đã xác minh |
|---|---|---|---|
| `MOCK DATA` (`0.1.0-mock`, `seed=42`) | 37 | **37 PASS** | `raw=600`, loại `6` dòng thiếu chủ đích -> `Train=(415,10)`, `Val=(89,10)`, `Test=(90,10)` (`float32/int64`), `scaler_seen=415`, 10 negative probes (`NaN`, `±Inf`, empty, sai shape, `float64`, OOB label, thiếu/dư/lệch cột, lọt `label`) đều bắt đúng lỗi kỳ vọng. |
| `SYNTHETIC_B1_B2` (`Schema 1.0.0`) | 46 | **46 PASS** | Chạy đủ 3 profile `hcrl_frame_18` (`(75,18)`/`(18,18)`), `b2_baseline_a_23` (`(75,23)`/`(18,23)`), `b2_baseline_b_22` (`(75,22)`/`(18,22)`); chuỗi 3D `X_seq_3d=(66, 4, 22)` (chặn `6` cửa sổ vượt biên từ `72`); `INP-05` xác nhận `min_purge_gap_s = 3.3613 s > max_causal_window_s = 1.0 s`. |
| `B1_FIXTURE_12_ROWS` (5 tệp B1 nhúng) | 6 | **6 PASS** | `X_frame_18=(12, 18)` `float32`, `y_binary=(12,)` `int64` (`[0, 1]`), hữu hạn hoàn toàn (`span=8.0919`). |
| `GROUP_C_C1_C2` (`--c1-c2-output`) | 1 | **1 SKIP** | `GROUP_C_PIPELINE_OUTPUT_VALIDATION`: Skipped hợp lệ vì chưa truyền tệp đầu ra khóa mốc `04/12` từ Nhóm C. |
| `REAL_RAW_HCRL` (`./data/`) | 1 | **1 SKIP** | `REAL_RAW_HCRL_FULL_VALIDATION`: Skipped hợp lệ vì 5 tệp raw HCRL không nằm trong `./data/`. |

- **Xác minh 3 gói Artifact v1.1 (`--verify-npz`):** `mock_0_1_0_multiclass_tensors.npz` (`38 PASS`), `schema_v1_synthetic_b2_baseline_b_22_tensors.npz` (`49 PASS`, kèm `X_seq_3d (66, 4, 22)`), và `b1_fixture_12rows_hcrl_frame_18_tensors.npz` (`16 PASS`) đều khớp chính xác `array_sha256` ghi trong `.meta.json`.
- **Kiểm chứng tái lập (`--check-reproducibility`):** Tệp [reproducibility_comparison.json](outputs/sanity_check/reproducibility_comparison.json) xác nhận hai lần chạy độc lập cùng `seed=42` cho `counts_match=true`, `check_ids_and_statuses_match=true`, `tensor_summaries_and_sha256_match=true` trên cả 8 khóa tensor, `differences: []`.

*(Lưu ý đối chiếu: Kịch bản `examples/demo_pipeline.py`, `examples/run_integration_v1.py`, `src/eda.py` trên 3.000 mẫu MOCK đều thuộc bằng chứng `MOCK` / `SYNTHETIC` / `12` dòng B1 fixture; báo cáo tuyệt đối không trình bày các chỉ số này như hiệu năng trên dữ liệu HCRL thật.)*

---

## Chương 12. Nhật ký Quyết định, Rủi ro Mở và Lộ trình Đóng Giai đoạn 1 (`Mốc 04/12`)

### 12.1. Tổng hợp trạng thái các hạng mục kỹ thuật & quyết định liên quan A2

| Mã / Hạng mục | Nội dung quyết định | Trạng thái hiện hành | Điều kiện để chuyển `CONFIRMED` |
|---|---|---|---|
| **Miền & kiến trúc giao diện** | Miền CAN Bus; tách rạch ròi 16–18 cột thô với vector đặc trưng; giữ `0.1.0-mock` + `1.0.0`. | `CONFIRMED` (miền) / `PROPOSED` (Schema `1.0.0`) | `A1/A3/Mentor` duyệt hợp đồng `G1–G2`. |
| **`REQ-01` (`AC-01..AC-08`)** | Checklist kiểm định đặc tả đầu vào (`AC-01..07`) & hiệu năng định lượng hệ thống (`AC-08`: `A4` đề xuất `FPR < 1%`, `Latency < 5ms`). | `AC-01..07 PASS` (trên phạm vi đã chạy); **`AC-08 PARTIAL / OPEN`** | Chạy huấn luyện và đo hệ thống FL+BC trên dữ liệu thật sau mốc `04/12`. |
| **`D-01` & HCRL License (`B1 D1/D2`)** | Nguồn dataset chính thức (`HCRL Car-Hacking` vs `CICIoV2024`) và xác nhận giấy phép sử dụng HCRL. | **`OPEN / BLOCKED`** | Mentor phê duyệt văn bản `D1, D2`. |
| **`DEC-002` (`Shared Tail`)** | Loại bỏ hoàn toàn `891.068 × 4` dòng (`exclude`, còn `13.994.074`) hay cô lập (`isolate`) hay khử trùng giữ 1 bản (`14.885.142`). | **`PENDING APPROVAL`** | Mentor & A1/B2/B3/C1/C4 thống nhất chung (`C1` hiện giữ, `B2/B3` loại). |
| **`DEC-003` (`D4`: Task Mode)** | `Multiclass` (5 lớp HCRL) làm hướng chính và `Binary` làm baseline đối chứng. | **`PROPOSED / OPEN`** | Thử nghiệm ổn định Non-IID trên dữ liệu HCRL thật cùng `A3`. |
| **`DEC-005` (`B1 D6`: Metadata 17 vs 18 cột)** | Chuẩn hóa tên & giá trị `label_provenance` (`observed_flag` vs `observed`) và `segment_id` (`C1` bỏ vs `B1/B3/C4` có). | **`PENDING APPROVAL`** | `B1/B2/B3/C1/C4` khóa schema duy nhất trước `GĐ1-04`. |
| **`DEC-007` & `IR-06`** | Chọn profile chính (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`) và quy tắc byte thiếu trong DLC (`reject` vs `0+mask=1`). | **`PENDING APPROVAL`** | `B2` cập nhật tài liệu `§6.2` khớp `reject` hoặc chốt với `A2/C2`. |
| **`DEC-004` & `DEC-008`** | Phân chia client mô phỏng cho dữ liệu single-vehicle HCRL và tỷ lệ `purged_temporal_split` `70/15/15`, gap `1%`. | **`PENDING APPROVAL`** | `A3` triển khai đồng bộ `Temporal/Purge` và xác nhận `B3` partition plan. |
| **FL Scaling Strategy (`A3 vs A2`)** | `Fixed Protocol Scaling` (gồm `can_id` `11/29-bit`) vs `StandardScaler` vs `Federated Mean/Var Aggregation`. | **`OPEN`** | `A1/A3` chọn phương án trước vòng FL đầu tiên. |
| **`D-02` & `SEC-01..10`** | Kiến trúc mô hình chính thức (`MLP`, `1D-CNN`, `LSTM`, `CNN-BiLSTM`) và kiểm thử bảo mật `A4`. | **`OPEN / PENDING REVIEW`** | Chốt ở Giai đoạn 2 sau khi khóa đường ống dữ liệu. |

### 12.2. Các hành động kiểm chứng bắt buộc tại mốc `04/12`
1. **Khóa đầu ra Nhóm C (`C1 -> C2` trên chuỗi HCRL liên tục):** Sau khi C1–C2 áp dụng đúng `shared_tail_policy`, xử lý triệt để `72 NaN` bằng train-only `SimpleImputer` và `split-first`, chạy trực tiếp từ `A2_IDS_INPUT_SPEC/`:

```powershell
python examples/sanity_check_input_tensor.py --c1-c2-output <path_to_locked_output> --profile b2_baseline_b_22 --task-mode binary
```

   và kiểm chứng `GROUP_C_PIPELINE_OUTPUT_VALIDATION` cùng `verify_purge_gap_coverage()` (`INP-05`) trên từng tệp HCRL đầy đủ (`DoS, Fuzzy, gear, RPM, normal_run`).
2. **Sửa hai điểm đóng gói ở `C4` (`Dockerfile` lên Python `>= 3.10`, sửa regex/case tên file HCRL, đồng bộ 17/18 cột)** trước khi thực hiện hợp nhất mã nguồn `A2_IDS_INPUT_SPEC` vào `SGOD-Group6-IDS` (`GĐ1-04` / `IR-10`).

---

## Chương 13. Kết luận

Qua tái kiểm định toàn diện hồ sơ SGOD Tuần 1, Tuần 2 và Thư viện Nghiên cứu, nhiệm vụ **A2** đã hoàn thành việc chuẩn hóa kiến trúc đặc tả đầu vào đa phiên bản (`0.1.0-mock` tương thích `A3` và `Schema 1.0.0` tích hợp `B1/B2/B3/C1/C2`), đồng thời khắc phục có bằng chứng các rủi ro sai lệch thứ tự đặc trưng, giải mã sai chuỗi hex CAN payload, nhầm lẫn byte `0x00` thật với padding, rò rỉ thống kê trước split và rò rỉ qua ranh giới cửa sổ thời gian/đoạn đuôi trùng.

Mã nguồn `A2_IDS_INPUT_SPEC` phiên bản `1.1.1-sanity` đã được kiểm chứng thực tế trên Python `3.13.9` với **`77/77 pytest PASSED (41.25s)`**, Sanity Check đạt **`89 PASS / 0 FAIL / 2 SKIP`**, verify `.npz` SHA-256 đạt toàn bộ, và kiểm tra tái lập `reproducible: true`. Hai hạng mục `SKIP` còn lại (`GROUP_C_PIPELINE_OUTPUT_VALIDATION` và `REAL_RAW_HCRL_FULL_VALIDATION`) cùng các quyết định `D-01/D-02`, `DEC-002..009`, `IR-06` và ngưỡng `REQ-01 AC-08` được giữ nguyên trạng thái trung thực `OPEN / PENDING REVIEW / SKIP` để phục vụ phiên nghiệm thu kỹ thuật cùng Reviewer A3, A1 và Mentor ở mốc `04/12`.

---

## Tài liệu Tham khảo

1. **`[R01]`** A. Bounceur, M. Ibrahim, M. Saqib, N. Ahmed, S. Jabbar, M. M. Iqbal, Q. G. K. Safi, and A. Ahmad, "Privacy-preserving multiclass intrusion detection in in-vehicle CAN networks using federated learning," *Scientific Reports* (Nature Portfolio), 2026, DOI: `10.1038/s41598-026-64490-z`.
2. **`[R02]`** V.-D. Nguyen, A. Abeshu Diro, N. Chilamkurti, W. Heyne, and K. T. Phan, "A Novel Blockchain-Enabled Federated Learning Scheme for IoT Anomaly Detection," *IEEE Transactions on Machine Learning in Communications and Networking*, vol. 3, pp. 798–813, 2025, DOI: `10.1109/TMLCN.2025.3585842`.
3. **`[R03]`** F. Kausar, S. Hussain, K. Walker, and A. Imam, "Blockchain-Integrated Federated Learning Framework for Detecting False Data Injection Attacks in Power Systems With Homomorphic Encryption," *IEEE Open Access Journal of Power and Energy*, vol. 12, pp. 819–832, 2025, DOI: `10.1109/OAJPE.2025.3631069`.
4. **`[R04]`** O. A. Oyedemi, M. O. Ajinaja, and Y. E. Ogunwale, "A Hybrid Federated Learning and Blockchain Framework for Privacy-Preserving Intrusion Detection in IoT Networks," *Cureus Journal of Computer Science*, vol. 3, `e44389-026-00128-5`, Jun. 2026, DOI: `10.7759/s44389-026-00128-5`.
5. **`[R05]`** F. Bessaad, F. B. Ktata, and K. B. Kalboussi, "Intelligent Intrusion Detection System Based on Blockchain Technology," in *Proc. 2023 IEEE Afro-Mediterranean Conference on Artificial Intelligence (AMCAI)*, pp. 1–7, Dec. 2023, DOI: `10.1109/AMCAI59331.2023.10431515`.
6. **`[HCRL-2016]`** H. M. Song, H. R. Kim, and H. K. Kim, "Intrusion detection system based on the analysis of time intervals of CAN messages for in-vehicle network," in *Proc. 2016 International Conference on Information Networking (ICOIN)*, pp. 429–434, 2016.
7. **`[HCRL-2020]`** H. M. Song, J. Woo, and H. K. Kim, "In-vehicle network intrusion detection using deep convolutional neural network," *Vehicular Communications*, vol. 21, 100198, Jan. 2020, DOI: `10.1016/j.vehcom.2019.100198`.
8. **`[SGOD-LIB]`** *SGOD Research Library V1.0* (`20/11/2026`): `README_SGOD_RESEARCH_LIBRARY.txt`, `SOURCE_REGISTER.txt`, `SHA256_MANIFEST.txt`, và các tài liệu tổng hợp trong `06_SYNTHESIS_AND_ANALYSIS/` & `07_TECHNICAL_DECISION_LOG/`.
9. **`[SGOD-W1-W2]`** Hồ sơ nội bộ SGOD Nhóm 6 Tuần 1 & Tuần 2: `A1-01 V1.3`, `A1-02 R4.3`, `REQ-01 V1.3`, `Architecture V1.4 Clarified & V2` (`SGOD_A1_W02_Ra_giao_dien.md`), `A3 Bao_cao_A3_W02_v0.5`, `A4 v0.5`, `B1 data_specification_v0.2.md & eda_real`, `B2 w02_b2/*` (`feature_extraction_spec_v1.md`, `audit_report.md`, `71/71` test), `B3 w02_b3/*` (`labeled_sample.csv`, `manifest.json`), `C1 w02_c1`, `C2 v0.3.0`, `C3 data_validation`, `C4 SGOD-Group6-IDS`, cùng báo cáo tái kiểm định [A2_FULL_REAUDIT_W1_W2.md](A2_FULL_REAUDIT_W1_W2.md), [A2_W1_W2_TRACEABILITY.md](A2_W1_W2_TRACEABILITY.md), và [A2_REPORT_CHANGELOG.md](A2_REPORT_CHANGELOG.md).
