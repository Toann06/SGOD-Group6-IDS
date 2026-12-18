# BÁO CÁO TÁI KIỂM ĐỊNH TOÀN DIỆN A2 (W1 + W2 RE-AUDIT REPORT)

- **Dự án:** SGOD — Hệ thống Phát hiện Xâm nhập (IDS) ứng dụng Học liên kết (Federated Learning) và Blockchain trong mạng điều khiển phân tán (CAN Bus)
- **Phạm vi kiểm định:** Toàn bộ hồ sơ SGOD Tuần 1 (`SGOD_Tuan_1`), Tuần 2 (`SGOD_Tuan_2`), Thư viện nghiên cứu (`SGOD_RESEARCH_LIBRARY`), và hệ thống mã nguồn/kiểm thử/tài liệu A2 (`A2_IDS_INPUT_SPEC/`, phiên bản `1.1.1-sanity`)
- **Ngày thực hiện:** 02/12/2026
- **Kỹ năng Agent Skills đã đọc và áp dụng:** `scientific-writing`, `docs-guard`, `verification-before-completion`, `comprehensive-review-full-review`, `citation-management`, `code-review-excellence`

---

## 1. Tóm tắt Điều hành Kết quả Re-Audit

Cuộc tái kiểm định (`Full Re-Audit`) đối chiếu trực tiếp bốn nguồn bằng chứng độc lập: (i) tài liệu kiến trúc và yêu cầu Tuần 1 + Tuần 2 (`A1, A3, A4`), (ii) đặc tả và kiểm thử dữ liệu HCRL Tuần 1 + Tuần 2 (`B1, B2, B3`), (iii) đường ống thực thi/kiểm chứng/đóng gói Tuần 1 + Tuần 2 (`C1, C2, C3, C4`), và (iv) mã nguồn + log thực chạy thực tế của mô-đun A2 (`v1.1.1-sanity`).

**Kết luận tổng quát về trạng thái A2:**
1. **Phần mã nguồn A2 (`src/` + `tests/` + `examples/`) đã vượt xa tài liệu báo cáo cũ:** Hiện tại toàn bộ 9 tệp test của A2 đã đạt **77/77 PASSED (41.25s)** trên Python `3.13.9` + `pytest 8.4.2`, trong đó riêng mô-đun Sanity Check `1.1.1-sanity` đạt **89 PASS / 0 FAIL / 2 SKIP (Total = 91, exit_code = 0)** và **17/17 test PASSED** trong `tests/test_input_tensor_sanity_check.py`, kèm kiểm tra tái lập `reproducible: true` (`differences: []`).
2. **Báo cáo A2 cũ (`A2_RESEARCH_REPORT_FINAL.md` và `.docx v1.2`) bị lỗi thời và chứa mâu thuẫn nội tại:** Bản `.md` vẫn ở mốc `0.1.0-mock` (`35/35 PASSED`, ngày `25/11/2026`), tuyên bố sai rằng chưa có đầu vào W1 và Nhóm B; bản `.docx v1.2` (`26/11/2026`) chắp vá Chương 8 vào Chương 1–7 cũ nên mâu thuẫn trực tiếp ngay trong cùng một tài liệu (Chương 1.2 nói chưa có đầu vào Nhóm B/A1, Chương 8 lại tích hợp B1/B2; Chương 7 dừng ở `60/60 PASSED`, thiếu toàn bộ `v1.1.1-sanity` và các kết quả đối chiếu W1+W2 của C1–C4/A3/A4/B3).
3. **Phát hiện 9 mâu thuẫn kỹ thuật liên nhóm thực sự giữa A1, A2, A3, A4, B1, B2, B3, C1, C2, C3, C4:** Cần được phơi bày minh bạch trong báo cáo nghiên cứu A2 thay vì che giấu hoặc tự ý hợp thức hóa thành quyết định đã chốt.

---

## 2. Phân tách Lớp Sự thật (Truth Layer Separation)

Tuân thủ quy tắc `verification-before-completion` và `docs-guard`, mọi kết quả trong hệ thống SGOD được phân tách cứng thành 5 mức độ tin cậy:

| Mức bằng chứng | Phạm vi thực tế đã chạy & kiểm chứng | Không được suy diễn thành |
|---|---|---|
| **VERIFIED (Local Mock + Synthetic + B1 Fixture 12 dòng)** | Bộ test A2 `77/77 PASSED`; Sanity Check `89 PASS / 0 FAIL / 2 SKIP`; `--verify-npz` (`mock_10`, `b2_baseline_b_22`, `hcrl_frame_18`); `--check-reproducibility` (`reproducible: true`); B1 `14/14` & B2 `71/71` trên fixture riêng; A3 `25/25` trên MOCK; C2 `9/9` trên mẫu 18 dòng B3; C3 `17/17` trên unit dict 5 trường. | Không đồng nghĩa đã xác minh toàn bộ HCRL 17,55 triệu dòng hoặc đã nghiệm thu toàn hệ thống FL+Blockchain. |
| **VERIFIED ON FULL HCRL RAW (Bên ngoài A2 — bởi B1/B2/B3/C1/C3)** | B1 & C1 đọc 5 tệp thô verified SHA-256 (`17,558,347` dòng đọc = `17,558,346` hợp lệ + `1` dòng lỗi `normal_run_data.txt:988872`); B2 & B3 kiểm chứng shared tail `891,068 × 4 = 3,564,272` dòng (`13,994,074` bản ghi hợp lệ sau loại tail); C1 xuất `frames.csv` `1,746,815,541` bytes; C3 `run_dataset_validation.py` kiểm `17,558,347` dòng. | **A2 chưa từng tự chạy trực tiếp trên 5 tệp HCRL thô** (`REAL_RAW_HCRL_FULL_VALIDATION = SKIP` do `./data/` không chứa 5 tệp raw vì kích thước/chưa bàn giao vào gói A2). |
| **IMPLEMENTED & CODE-AUDITED** | Các hàm trong `A2_IDS_INPUT_SPEC/src/*.py` (bao gồm vá `M-01`, `M-02`, `M-03`, `INP-05`, `audit_pipeline_leakage()` 7 chiều, `stream_transform_normalized_csv()`, `encode_can_id_fixed_domain()`, `encode_can_id_bit_vector()`). | Các cấu hình chưa có quyết định phê duyệt chính thức từ Mentor/A1 (`PROPOSED`). |
| **PROPOSED / OPEN / PENDING REVIEW** | `D-01` (CICIoV2024 vs HCRL), `D-02` (MLP vs 1D-CNN vs LSTM vs CNN-BiLSTM), `DEC-002..009`, `REQ-01` ngưỡng FPR/Latency định lượng (`OI-12` / A4 `[TARGET/OPEN]`), chuẩn hóa FL (`Fixed-Domain` vs `Federated Mean/Var`), `Binary` vs `Multiclass`. | Không được ghi là `CONFIRMED` hoặc `APPROVED`. |
| **BLOCKED / SKIP / NOT_IMPLEMENTED** | `REAL_RAW_HCRL_FULL_VALIDATION` (`SKIP` tại A2), `GROUP_C_PIPELINE_OUTPUT_VALIDATION` (`SKIP` do chưa truyền `--c1-c2-output` bản khóa mốc `04/12`), `REQ-01 AC-08` (`PARTIAL / E-08 BLOCKED` thiếu metric hệ thống thật), `A3 Temporal/Purge` (`NOT_IMPLEMENTED` tại A3), `A4 SEC-01..10` (`Pending Review`). | Không bao giờ được quy đổi `SKIP` thành `PASS`. |

---

## 3. Kiểm định Chéo 9 Mâu thuẫn Kỹ thuật Nghiêm trọng (W1 + W2)

### Mâu thuẫn 1 — Dataset chính thức (`D-01`): `CICIoV2024` (A1/A4) vs `HCRL Car-Hacking` (B1/B2/B3/C1/C2/C3/C4)
- **Thực trạng:** `A1-01 V1.3` (Tuần 1) và `A4 V1.5` ưu tiên dataset tham chiếu `CICIoV2024` (theo bài báo `R01`), thậm chí A1-01 mô tả `FS-01` gồm thập phân CAN ID, MinMax `[0,1]` và cửa sổ `W=10`. Ngược lại, toàn bộ nhóm dữ liệu và kỹ thuật thực thi `B1, B2, B3, C1, C2, C3, C4` trong Tuần 1 & Tuần 2 đều triển khai thực tế trên bộ **HCRL Car-Hacking** (`DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`, `normal_run_data.txt`).
- **Tác động lên A2:** Không thể khóa cứng chỉ 1 schema 10 cột dạng `CICIoV2024`. A2 giải quyết bằng kiến trúc hai lớp: giữ `0.1.0-mock` (`mock_10`, tương thích ngược A3/MOCK) song song với `Schema 1.0.0` (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`) cho HCRL, giữ nguyên `D-01` ở trạng thái `OPEN`.

### Mâu thuẫn 2 — Nội tại Tài liệu Gốc `R01`: `CICIoT2024` vs `CICIoV2024` & Rò rỉ Dữ liệu Algorithm 1
- **Phát hiện trực tiếp từ PDF `R01` (`s41598-026-64490-z_reference.pdf`):** Chính tác giả bài báo `R01` viết nhầm `"CICIoT2024"` tại Abstract (tr. 2) và Dataset Availability (tr. 50), dù đường dẫn Kaggle (`ciciov2024decimalcsv`), phần 3–4, Bảng 2 và Thuật toán 1 (tr. 3, 18–20, 27, 47–48) thực chất sử dụng **`CICIoV2024`**. Đồng thời, Thuật toán 1 của R01 thực hiện `Standard Scaling` và `upsampling` (300.000 mẫu/lớp) trên toàn tập $D$ *trước* khi chia 80:20 và phân về 5 client, tạo rò rỉ thống kê và bản sao (và Hình 6 vs Hình 14 cũng có ma trận nhầm lẫn gần như trùng khít).
- **Cách A2 xử lý:** Phản biện rõ trong Chương 2; thực thi quy tắc *split-first* (tách Train/Val/Test rồi mới fit imputer/scaler chỉ trên `X_train`) và giữ bản ghi trùng tự nhiên theo chu kỳ CAN thay vì nhân bản hay xóa mù quáng trước khi chia tập.

### Mâu thuẫn 3 — Biến dạng Số cột & Cấu trúc Bảng (`5 vs 15/16 vs 17 vs 18` cột) giữa B1, B2, B3, C1, C3, C4
- **Bằng chứng thực tế trong code W1 + W2:**
  - `B2 W1/W2` trong văn xuôi/docstring ghi **"15 cột"** (`schema_v1.md`, `feature_extraction.py` L5, `can_parser.py` L39), nhưng danh sách cột thực tế `SCHEMA_COLS_W01_B2` có **16 cột** (`timestamp, can_id, dlc, data_0..data_7, flag_raw, label, attack_type, source_file, source_line`).
  - `B1` (`preprocess.py`) và `B3` (`labeled_sample.csv`) xuất **18 cột** (`16` cột B2 + `label_provenance` + `segment_id`), nhưng tài liệu B1 `data_specification_v0.2.md` đôi chỗ ghi `15+2=17`.
  - `C1` (`src/c1_cleaner.py` W2) chỉ xuất **17 cột** (cố ý bỏ `segment_id` vì chưa có quy tắc phân đoạn duyệt chính thức), trong khi `C4` (`tests/smoke_test.py` W2 L188–192) kiểm tra cứng danh sách **18 cột** `ALL_EXPECTED_COLS` — khiến đầu ra của C1 sẽ **FAIL** nếu đưa thẳng vào smoke test của C4!
  - `C3` (`src/data_validation/validator.py` W2) lại kiểm tra dictionary **5 trường** (`timestamp, can_id, dlc, payload, label`) thay vì CSV chuẩn hóa 16–18 cột.
- **Cách A2 xử lý:** `A2 Schema 1.0.0` định nghĩa tường minh `NORMALIZED_BASE_COLUMNS_16` và `NORMALIZED_COLUMNS_18`, đồng thời `adapter.py` và `sanity_check.py` (kèm bản vá `M-01`) tự động hỗ trợ CSV chuẩn hóa `16–18` cột và phân biệt G1 18-col (`10` feature + metadata) với `mock_10` thuần túy.

### Mâu thuẫn 4 — Chính sách Đoạn đuôi trùng 891.068 dòng (`Shared Tail`, `DEC-002`)
- **Bằng chứng:** 4 tệp CSV HCRL đều kết thúc bằng đúng `891,068` dòng 100% Flag `R` (`0` tấn công, SHA-256 lõi byte-đồng nhất `8dc026b6...` ở B1 và `224ee335...` ở B2) trong khoảng `[1478200727.419470, 1478201209.058944]` (`4 × 891,068 = 3,564,272` dòng). Trong Tuần 1/đầu Tuần 2, cấu hình cũ gán tail về `train` gây nghịch đảo thời gian (`Train max 1478200727.957717 > Test min 1478198381.761832`); sau đó B2/B3 đổi mặc định thành `exclude` (còn `13,994,074` dòng), nhưng `C1` vẫn giữ toàn bộ shared tail trong `frames.csv` (`17,558,346` dòng), còn `C4 smoke_test.py` lại assert cấm bất kỳ dòng shared tail nào xuất hiện, trong khi `DEC-002` vẫn đang `PENDING APPROVAL`.
- **Cách A2 xử lý:** `purged_temporal_split()` tham số hóa `shared_tail_policy ∈ {"exclude", "isolate", "keep"}` (mặc định `"exclude"` cho benchmark sạch, hoặc `"isolate"` để đánh giá riêng không rò rỉ), bảo toàn khả năng thích nghi bất kể Mentor chốt phương án nào.

### Mâu thuẫn 5 — Byte thiếu trong DLC (`IR-06`) và Lỗi `72 NaN` + Lệch CSV/`X.npy` tại C2 W2
- **Bằng chứng kép:**
  1. `B2` (`feature_extraction_spec_v1.md §6.2` & `feature_extraction.py` L146–150) mô tả điền `0.0` kèm `payload_mask_i = 1` cho byte thiếu bên trong DLC (`i < dlc`), đồng thời chính `feature_extraction.py` dùng `pd.to_numeric(..., errors="coerce")` làm chuỗi hex như `"ab"` thành `0.0` và `"68"` thành thập phân `68` thay vì `104`! (Ngược lại `B2 preprocessing_demo.py validate_row()` lại từ chối byte thiếu trong DLC). A2 (`src/adapter.py`) mặc định `within_dlc_missing_policy="reject"` (và tùy chọn `"mark_missing"` giữ `NaN + mask=0`), giải mã hex chuẩn xác.
  2. `C2 W2 v0.3.0` (`src/c2_week2.py`) khi chạy trên mẫu phân tầng 18 dòng của B3 (`labeled_sample.csv`) cho profile `b2_baseline_a_23` và `b2_baseline_b_22` tạo ra đúng **72 giá trị `NaN`** (`18` dòng × `4` đặc trưng thời gian bị reset do khoảng cách giữa các hàng chọn lọc phân tầng > `1.0s`). C2 tạm thời dùng `.fillna(0.0)` toàn cục trên `X.npy` (`nan_inf_before_fill: 72`), *không* fit `SimpleImputer(median)` trên Train, và lưu `features_with_label.csv` *trước* bước `fillna(0)` khiến file CSV chứa `NaN` trong khi `X.npy` toàn số `0`!
- **Cách A2 xử lý:** Trong `A2`, nguyên nhân 72 NaN được nhận diện và kiểm chứng tự động qua cờ `--c1-c2-output` (`IR-07` / test `test_group_b_group_c_external_c1_c2_ir07_nan_inf_detection`), đồng thời A2 xử lý các ô `NaN` nhân quả ở biên bằng `SimpleImputer(strategy="median")` chỉ fit trên `X_train` trước `Scaler`.

### Mâu thuẫn 6 — Chuẩn hóa `can_id` & Chiến lược FL Non-IID: `Fixed Protocol` (A3) vs `StandardScaler` (A2) vs `can_id_int` thô (B2)
- **Thực trạng:** B2 Baseline-A đưa số nguyên `can_id_int` thô (`0..2047`) vào ma trận đặc trưng nhưng thừa nhận nguy cơ **shortcut learning** vì thực nghiệm B1 chứng minh trên HCRL: `DoS` gắn `100%` với ID `0000` (`587,521` mẫu T / `0` R), `gear` gắn với `043f` (`597,252` T), `RPM` gắn với `0316` (`654,897` T). A3 v0.5 đề xuất `Fixed Protocol Scaling` (`data_i/255.0`, `dlc/8.0`, `can_id/max_id`) để đảm bảo tính đồng nhất `B0 vs B1` ở môi trường Non-IID; `A4` đề xuất đối chứng `ablation no_can_id`. Trong khi đó `C2 W2` không chạy bất kỳ scaler nào (`split_scaling_status: "NOT IMPLEMENTED"`).
- **Cách A2 xử lý:** A2 hỗ trợ song song cả `b2_baseline_a_23` (có ID) và `b2_baseline_b_22` (không ID — phù hợp ablation của A4), cung cấp `encode_can_id_fixed_domain()` (hỗ trợ 11-bit/29-bit tách biệt `type_separated`), `encode_can_id_bit_vector()`, và so sánh tường minh 3 chiến lược chuẩn hóa FL (Fixed-Domain, Global Stats, Federated Mean/Var) trong báo cáo.

### Mâu thuẫn 7 — Hình thái Tensor & Lộ trình Mô hình (`D-02`): `(10,)` / `(18/22/23)` vs `(16, 12)` vs `W=10`
- **Bằng chứng:** `A1-01 V1.3` ghi cửa sổ `W=10` và `MLP -> Hybrid CNN-BiLSTM`; `A2 W1` ghi `MLP Baseline -> 1D-CNN -> LSTM`; `A4 v0.5` (`DF-2`) ghi ví dụ minh họa tensor `(16, 12)` cho `1D-CNN`. A1 W2 (`SGOD_A1_W02_Ra_giao_dien.md`) đã xác nhận `(16, 12)` của A4 chỉ là minh họa, không tương đương với `hcrl_frame_18` / `b2_baseline_a_23` / `b2_baseline_b_22`.
- **Cách A2 xử lý:** Thiết kế `validate_feature_tensor()` nhận `d = spec.n_features` động (`10, 18, 22, 23`), tensor 2D `(B, d)` là chuẩn gốc và 3D nhân quả `(B_seq, L, d)` tùy chọn với kiểm tra ranh giới chặt chẽ `build_causal_3d_sequences()`.

### Mâu thuẫn 8 — Lỗ hổng Kiểm chứng Toàn vẹn C3 (`validator.py`) và Xung đột Thứ tự Giao dịch Blockchain (A1 vs C3/A4)
- **Bằng chứng:** Tài liệu thiết kế A1 V1.4 / V2 (`G5–G6`) yêu cầu client băm cập nhật (`SHA-256`) ghi lên Blockchain để Server kiểm chứng trước khi `FedAvg`. Tuy nhiên: (i) C3 W1 `metadata_spec.md` thiếu trường `dataSize` trong bản ghi hash, xung đột enum trạng thái (`VERIFIED` vs `VALID`) và trình tự Commit-before-Aggregate so với A1; (ii) C3 W2 (`src/data_validation/validator.py`) thực tế chỉ validate dictionary 5 trường, không kiểm tra `SHA-256`, không kiểm tra CSV 16–18 cột, còn lỗi `NaN` timestamp và `-1` payload; (iii) C2 W2 hàm `sha256_file` chuẩn hóa `LF -> CRLF` trước khi băm trong khi B3/C1/C4 băm raw bytes trực tiếp.
- **Cách A2 xử lý:** A2 tách bạch vai trò kiểm định tensor đầu vào với sổ cái Blockchain, nhưng bổ sung `array_sha256` trực tiếp cho từng mảng `.npz` trong `.meta.json` và tài liệu hóa đầy đủ sự bất đồng nhất hash CRLF/LF để C1–C4 đồng bộ ở giai đoạn tích hợp `GĐ1-04`.

### Mâu thuẫn 9 — Sai lệch Môi trường Đóng gói C4 (`Python 3.9-slim` & Tên file lowercase)
- **Bằng chứng:** `C4/infrastructure/Dockerfile` dùng `python:3.9-slim`, nhưng mã nguồn `C1` (`c1_cleaner.py`), `C2` (`loader.py` dùng `str | Path` PEP 604) và `A2` đều dùng cú pháp Python `>= 3.10` (`A2` chạy trên `3.13.9`, `C2` chạy trên `3.15.2`, `C1` chạy trên `3.12.14`). Ngoài ra `C4 smoke_test.py` giả định tên file thô chữ thường (`dos_dataset.csv`) dễ gây lỗi trên hệ thống file phân biệt hoa/thường như Linux container từ chính Dockerfile đó (tên thật là `DoS_dataset.csv`, `Fuzzy_dataset.csv`, `RPM_dataset.csv`).

---

## 4. Kết quả Kiểm định Mã nguồn A2 Hiện hành (`v1.1.1-sanity`)

| Hạng mục | Bằng chứng log trong repo | Kết quả thực chạy | Ghi chú kiểm định |
|---|---|---|---|
| **Biên dịch cú pháp** | `python -m compileall -q src tests examples` | `Exit 0` | Đã kiểm trong `pack_a2_handover.ps1` (`[1/7]`). |
| **Test Sanity Check** | [pytest_sanity_check.txt](outputs/sanity_check/pytest_sanity_check.txt) | **17/17 PASSED (36.95s)** | Gồm nhóm A–E, `INP-05`, `IR-07` C1/C2 probe, `M-01` auto-detect (`10/18/22/23` & G1). |
| **Full Test Suite A2** | [pytest_full_suite.txt](outputs/sanity_check/pytest_full_suite.txt) | **77/77 PASSED (41.25s)** | Đủ 9 tệp test (`0 failed, 0 skipped`). |
| **Sanity Check CLI** | [sanity_check_summary.json](outputs/sanity_check/sanity_check_summary.json) | **89 PASS / 0 FAIL / 2 SKIP** | `2 SKIP`: thiếu `--c1-c2-output` khóa & thiếu 5 file raw HCRL trong `./data/`. |
| **Verify Artifacts v1.1** | `pack_a2_handover.ps1 [3/7..5/7]` + `artifacts/sanity_check_v1.1/*.meta.json` | **PASS** (`mock_10`: 38, `b2_baseline_b_22`: 49, `hcrl_frame_18`: 16) | Khớp `array_sha256`, `float32/int64`, `X_seq_3d=(66,4,22)`. |
| **Reproducibility Check** | [reproducibility_comparison.json](outputs/sanity_check/reproducibility_comparison.json) | **`reproducible: true`** (`differences: []`) | 8 khóa tensor khớp SHA-256 giữa 2 lần chạy độc lập. |
| **Legacy v1.2 Evidence** | `outputs/test_evidence/pytest_results.txt` | `60/60 PASSED (5.27s)` (`26/11/2026`) | Giữ nguyên làm đối chiếu lịch sử tại workspace; bản mới nhất là `77/77 PASSED`. |

---

## 5. Kết luận & Khuyến nghị Trước Mốc `04/12`

1. **Báo cáo `A2_RESEARCH_REPORT_FINAL` phải được viết lại toàn bộ** (bản v2.0) để hợp nhất thành một mạch logic duy nhất phản ánh trung thực cả `W1`, `W2`, các mâu thuẫn liên nhóm và bằng chứng `77/77` / `89 PASS` thực tế.
2. **Việc cần khóa trước `04/12`:** Nhóm B & Nhóm trưởng/Mentor cần chốt `D-01`, `D-02`, `DEC-002` (`exclude` vs `isolate`), `DEC-003` (Binary/Multiclass), `DEC-005` (`label_provenance`/`segment_id`), `DEC-007` (profile chuẩn `18/22/23`), và quy tắc `IR-06` (`reject` vs `0+mask=1`).
3. **Kiểm định thực nghiệm bắt buộc sau khi Nhóm C khóa đường ống:** Chạy `python examples/sanity_check_input_tensor.py --c1-c2-output <file> --profile <profile> --task-mode <binary|multiclass>` trên toàn bộ dữ liệu HCRL thật để đóng `GROUP_C_PIPELINE_OUTPUT_VALIDATION` và `REAL_RAW_HCRL_FULL_VALIDATION`.
