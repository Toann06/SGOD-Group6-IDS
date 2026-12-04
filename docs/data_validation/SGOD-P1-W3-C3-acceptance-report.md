# SGOD-P1-W03-C3 — BÁO CÁO KIỂM THỬ VÀ NGHIỆM THU PIPELINE

## 1. Thông tin nhiệm vụ

| Hạng mục | Nội dung |
|---|---|
| Mã nhiệm vụ | SGOD-P1-W03-C3 |
| Tên nhiệm vụ | Kiểm thử lỗi pipeline, lập log nghiệm thu và kiểm tra artifact hash |
| Người phụ trách | C3 |
| Reviewer đề xuất | A4 |
| Yêu cầu liên quan | REQ-03 |

**Trạng thái:** Đã hoàn thành các hoạt động kiểm thử C3, kiểm thử hồi quy B2 sau cập nhật và tạo các artifact phục vụ nghiệm thu. Hiện đang chờ reviewer A4 kiểm tra và xác nhận nghiệm thu cuối cùng.

## 2. Mục tiêu

Nhiệm vụ nhằm kiểm tra pipeline tiền xử lý dữ liệu do nhóm B2 cung cấp, tập trung vào các trường hợp dữ liệu lỗi, dữ liệu biên và khả năng tái lập kết quả.

Các mục tiêu cụ thể:

- Kiểm tra khả năng phát hiện và xử lý dữ liệu đầu vào không hợp lệ.
- Kiểm tra tính nhất quán giữa các phương thức đọc dữ liệu.
- Kiểm tra các trường hợp liên quan đến timestamp, DLC và payload.
- Kiểm tra khả năng lưu và tải lại pipeline.
- Ghi nhận kết quả thực thi và các lỗi phát hiện được.
- Tạo danh sách mã SHA-256 để hỗ trợ kiểm tra tính toàn vẹn của artifact.
- Thực hiện kiểm thử hồi quy để đánh giá ảnh hưởng của các cập nhật đối với pipeline B2.

C3 chỉ thực hiện kiểm thử, ghi nhận và báo cáo kết quả; không tự ý thay đổi logic tiền xử lý thuộc phạm vi phụ trách của B2.

## 3. Đầu vào và các thành phần phụ thuộc

Các thành phần được sử dụng:

- Pipeline tiền xử lý từ nhóm B2.
- Module trích xuất đặc trưng.
- Module xử lý segment và timestamp.
- Schema dữ liệu và tài liệu đặc tả từ W01–W02.
- Dữ liệu tổng hợp phục vụ các trường hợp kiểm thử.
- Các bộ kiểm thử hiện có trong repository.

**Phạm vi dữ liệu:** Bộ kiểm thử C3 sử dụng dữ liệu tổng hợp để kiểm tra các trường hợp biên. Chưa thực hiện nghiệm thu toàn bộ dataset HCRL.

**Giới hạn quy mô:** 31/31 test C3 chạy trên dữ liệu tổng hợp; chưa chạy preprocessing/nghiệm thu toàn bộ khoảng 17,55 triệu dòng của HCRL. Kết quả này không thay thế kiểm thử toàn tập.

## 4. Phạm vi kiểm thử

| Mã test | Nội dung kiểm thử | Kết quả mong đợi |
|---|---|---|
| C3-01 | Timestamp CSV không hữu hạn | Từ chối dữ liệu không hợp lệ |
| C3-02 | Timestamp TXT sai định dạng | Không chấp nhận bản ghi sai định dạng |
| C3-03 | Giá trị byte trong payload | Từ chối giá trị không hợp lệ |
| C3-04 | Kiểu dữ liệu DLC | Từ chối DLC có kiểu dữ liệu không hợp lệ |
| C3-05 | Trích xuất payload | Không chấp nhận byte nằm ngoài phạm vi cho phép |
| C3-06 | Fit pipeline với timestamp không hợp lệ | Từ chối dữ liệu không hợp lệ |
| C3-07 | Transform trước khi fit | Phát sinh lỗi phù hợp |
| C3-08 | Lưu và tải lại pipeline | Kết quả transform trước và sau khi tải lại giống nhau |
| C3-09 | Kiểm tra artifact hash | Xác minh SHA-256 chính xác |

Ngoài các trường hợp kiểm thử C3, nhiệm vụ còn thực hiện kiểm thử hồi quy trên bộ test `tests/preprocessing` nhằm kiểm tra các chức năng tiền xử lý hiện có sau khi B2 cập nhật mã nguồn.

## 5. Quy trình thực thi

### 5.1. Chạy bộ kiểm thử C3

**Lệnh thực hiện:**

```bash
python -m pytest tests/unit/data_validation -v
```

**Mục đích:** Kiểm tra các trường hợp dữ liệu biên, dữ liệu không hợp lệ và các chức năng liên quan đến tính toàn vẹn artifact.

### 5.2. Tạo báo cáo nghiệm thu và artifact hash

**Lệnh thực hiện:**

```bash
python scripts/data_validation/run_c3_acceptance.py
```

Script thực hiện các công việc:

- Chạy bộ kiểm thử C3.
- Ghi nhận kết quả thực thi.
- Tạo file tổng hợp trạng thái nghiệm thu.
- Tạo manifest chứa mã SHA-256 của các artifact được lựa chọn.

### 5.3. Chạy bộ kiểm thử hồi quy B2

**Lệnh thực hiện:**

```bash
python -m pytest tests/preprocessing -v
```

**Mục đích:** Kiểm tra các chức năng tiền xử lý hiện có có tiếp tục đáp ứng các bài kiểm thử hồi quy sau khi B2 cập nhật mã nguồn hay không.

### 5.4. Lưu bằng chứng kiểm thử

Các kết quả được lưu tại:

```text
results/c3/week03/
├── acceptance_summary.json
├── test_results.txt
├── artifact_hashes.json
├── b2_preprocessing_test_results.txt
└── preprocessing_test_results.txt
```

Trong đó:

- `acceptance_summary.json`: Tóm tắt trạng thái thực thi bộ kiểm thử C3.
- `test_results.txt`: Log thực thi bộ kiểm thử C3.
- `artifact_hashes.json`: Danh sách mã SHA-256 của các artifact được lựa chọn.
- `b2_preprocessing_test_results.txt`: Log kiểm thử hồi quy B2 với kết quả 71/71 PASS, phục vụ đối chiếu yêu cầu kiểm thử hồi quy.
- `preprocessing_test_results.txt`: Log chạy toàn bộ bộ kiểm thử `tests/preprocessing` hiện tại, với kết quả 166/166 PASS.

## 6. Kết quả kiểm thử

### 6.1. Kiểm thử dữ liệu và các trường hợp biên của C3

**Lệnh thực thi:**

```bash
python -m pytest tests/unit/data_validation -v
```

**Kết quả ban đầu:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 31 |
| Thành công (PASS) | 27 |
| Thất bại (FAIL) | 4 |
| Cảnh báo (WARNING) | 1 |

**Trạng thái:** FAIL – Phát hiện 4 trường hợp biên chưa được xử lý đúng như mong đợi.

Sau khi nhóm B2 cập nhật mã nguồn pipeline, C3 tiến hành kiểm thử lại.

**Môi trường kiểm thử:**

- Hệ điều hành: Windows.
- Python: 3.12.8.
- Pytest: 9.2.0.

**Kết quả kiểm thử lại:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 31 |
| Thành công (PASS) | 31 |
| Thất bại (FAIL) | 0 |
| Cảnh báo (WARNING) | 1 |
| Thời gian thực thi | 2.19 giây |

**Trạng thái:** PASS

Toàn bộ 31 bài kiểm thử C3 đều đạt yêu cầu sau khi nhóm B2 cập nhật pipeline.

Bốn trường hợp biên được phát hiện trong lần kiểm thử ban đầu đã được kiểm thử lại thành công:

1. Kiểm tra payload byte có giá trị thập phân.
2. Kiểm tra DLC có kiểu dữ liệu boolean.
3. Kiểm tra payload byte vượt phạm vi cho phép.
4. Kiểm tra timestamp không hữu hạn trong quá trình fit pipeline.

Cảnh báo được ghi nhận từ plugin AnyIO trong quá trình thực thi pytest, không ảnh hưởng đến kết quả kiểm thử.

### 6.2. Kiểm thử hồi quy Pipeline B2

**Lệnh thực thi:**

```bash
python -m pytest tests/preprocessing -v
```

**Môi trường kiểm thử:**

- Hệ điều hành: Windows.
- Python: 3.12.8.
- Pytest: 9.2.0.

#### 6.2.1. Kết quả kiểm thử qua các giai đoạn

Để theo dõi ảnh hưởng của các thay đổi trong Pipeline B2, bộ kiểm thử `tests/preprocessing` được thực thi tại ba thời điểm khác nhau.

**Lần 1 – Trước khi B2 cập nhật mã nguồn:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 71 |
| Thành công (PASS) | 71 |
| Thất bại (FAIL) | 0 |
| Cảnh báo (WARNING) | 1 |
| Thời gian thực thi | 13.19 giây |
| Trạng thái | PASS |

**Lần 2 – Sau khi B2 cập nhật mã nguồn:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 71 |
| Thành công (PASS) | 71 |
| Thất bại (FAIL) | 0 |
| Cảnh báo (WARNING) | 1 |
| Thời gian thực thi | 2.90 giây |
| Trạng thái | PASS |

Đây là kết quả kiểm thử hồi quy theo phạm vi reviewer yêu cầu, nhằm xác nhận các thay đổi của B2 không làm ảnh hưởng đến những chức năng đã được kiểm thử trước đó.

**Lần 3 – Sau khi merge:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 162 |
| Thành công (PASS) | 162 |
| Thất bại (FAIL) | 0 |
| Cảnh báo (WARNING) | 1 |
| Thời gian thực thi | 3.57 giây |
| Trạng thái | PASS |

Đây là lần kiểm thử mới nhất trên code sau merge. Bộ kiểm thử hiện tại đã mở rộng lên 162 test và toàn bộ đều thực thi thành công, không ghi nhận test thất bại.

#### 6.2.2. Phạm vi kiểm thử

Bộ kiểm thử `tests/preprocessing` bao gồm các nhóm chức năng:

- Kiểm tra schema và ánh xạ nhãn.
- Kiểm tra DLC và Payload.
- Kiểm tra thứ tự Timestamp và ranh giới segment.
- Kiểm tra trích xuất đặc trưng.
- Kiểm tra rò rỉ dữ liệu giữa các tập Train, Validation và Test.
- Kiểm tra Manifest và tính toàn vẹn dữ liệu.
- Kiểm tra chuẩn hóa đặc trưng.
- Kiểm tra khả năng tái lập của quá trình chia dữ liệu.

Một cảnh báo tương thích được ghi nhận từ plugin AnyIO, liên quan đến API `CallSpec2` của pytest đã được đổi tên thành `CallSpec`. Cảnh báo này không làm test thất bại và không ảnh hưởng đến kết quả thực thi được ghi nhận.

#### 6.2.3. Tổng hợp kết quả

| Giai đoạn | Tổng số test | PASS | FAIL | Ý nghĩa |
|---|---:|---:|---:|---|
| Trước khi B2 cập nhật | 71 | 71 | 0 | Kết quả kiểm thử ban đầu |
| Sau khi B2 cập nhật | 71 | 71 | 0 | Kiểm thử hồi quy theo yêu cầu reviewer |
| Toàn bộ hiện tại | 166 | 166 | 0 | Kiểm thử bộ `tests/preprocessing`, gồm test transform timestamp mới |

**Lưu ý:** Log 71/71 chạy lại 71 test case hồi quy B2 baseline trên code hiện tại. Log 166/166 bao gồm toàn bộ test hiện tại trong `tests/preprocessing`, bao gồm các test timestamp mới.

Log kiểm thử hồi quy 71/71 được lưu tại:

`results/c3/week03/b2_preprocessing_test_results.txt`

Log toàn bộ preprocessing 166/166 được lưu riêng tại:

`results/c3/week03/preprocessing_test_results.txt`

#### 6.2.4. Bổ sung: Kiểm thử Timestamp trong Preprocessing Pipeline

Đã bổ sung các trường hợp kiểm thử cho hàm `transform()` nhằm đảm bảo Timestamp đầu vào phải là giá trị số hữu hạn.

Các trường hợp được kiểm thử:

- Timestamp là `NaN`.
- Timestamp là `+inf`.
- Timestamp là `-inf`.
- Timestamp không phải kiểu số (`"abc"`).

**Lệnh thực thi:**

```bash
python -m pytest tests/preprocessing/test_b1_gap.py -v
```

**Kết quả thực thi:**

| Chỉ số | Kết quả |
|---|---:|
| Tổng số test | 9 |
| Test thành công | 9 |
| Test thất bại | 0 |
| Thời gian thực thi | 0.16 giây |
| Warning | 1 |
| Trạng thái | PASS |

Cả 9 test đều thực thi thành công. Một cảnh báo tương thích từ plugin AnyIO được ghi nhận, không ảnh hưởng đến kết quả kiểm thử.

Kết quả này xác nhận các trường hợp Timestamp không hợp lệ nêu trên đã được kiểm thử thành công trong phạm vi `test_b1_gap.py`.

**Ghi chú:** Kết quả 9/9 là một lần chạy kiểm thử tập trung cho nhóm Timestamp. Không cộng kết quả này vào tổng số 162 test nếu các test đó đã nằm trong bộ `tests/preprocessing` ở lần chạy sau merge.

### 6.3. Kết quả chạy Acceptance Script

**Thời điểm chạy:** 2026-12-04 13:03:39 UTC

**Lệnh kiểm thử:**
```bash
python -m pytest tests/unit/data_validation -v
```

**Môi trường:** Windows, Python 3.12.8, pytest 9.2.0.

| Chỉ số | Kết quả |
|---|---:|
| Tổng số test | 31 |
| Passed | 31 |
| Failed | 0 |
| Warning | 1 |
| Thời gian chạy | 0.77 giây |
| Exit code | 0 |
| Trạng thái | PASS |

**Warning:** AnyIO pytest plugin phát cảnh báo `PytestRemovedIn10Warning` do sử dụng `CallSpec2`, tên này đã được đổi thành `CallSpec`. Cảnh báo không làm ảnh hưởng đến kết quả kiểm thử hiện tại.

**Kết quả Acceptance Script:**
- Pytest exit code: `0`.
- Acceptance status: `PASS`.
- Test log được ghi vào `test_results.txt`.
- Hash manifest được ghi vào `artifact_hashes.json`.
- Số artifact được kiểm tra: `6`.
- Artifact bị thiếu: `0`.

**Kết luận:** Bộ kiểm thử C3 chạy thành công với 31/31 test đạt. Acceptance Script hoàn thành với trạng thái PASS và ghi nhận đủ 6 artifact. Kết quả này xác nhận các test hiện có hoạt động đúng trên dữ liệu kiểm thử tổng hợp; chưa thay thế cho việc chạy preprocessing trên toàn bộ HCRL dataset.

### 6.4. Tổng kết kết quả kiểm thử

| Hạng mục | Kết quả |
|---|---|
| C3 data validation tests ban đầu | 27 PASS, 4 FAIL |
| C3 data validation tests sau cập nhật | 31/31 PASS |
| B2 regression tests trước cập nhật | 71/71 PASS |
| B2 regression baseline (71 test case, chạy lại trên code hiện tại) | 71/71 PASS |
| Toàn bộ `tests/preprocessing` hiện tại (bao gồm test transform timestamp) | 166/166 PASS |
| Kiểm thử timestamp trong `test_b1_gap.py` | 9/9 PASS |
| SHA-256 unit tests trong bộ C3 | PASS |
| Acceptance script lần mới nhất | PASS |
| Acceptance summary | Đã tạo |
| C3 test log | Đã tạo |
| B2 regression test log mới nhất | Đã tạo |
| Artifact hash manifest | PASS – 6 artifacts, không thiếu artifact |

**Kết luận:** Bộ kiểm thử C3 đạt 31/31 PASS ở lần kiểm thử lại đã ghi nhận. Bộ test B2 baseline đạt 71/71 PASS; toàn bộ `tests/preprocessing` hiện tại đạt 166/166 PASS, bao gồm các kiểm thử timestamp mới trong `test_b1_gap.py` (9/9 PASS). Acceptance script lần cập nhật ngày 04/12/2026 chạy thành công với exit code 0 và tạo manifest gồm 6 artifacts.

Các kết quả trên chỉ phản ánh phạm vi của từng bộ kiểm thử tự động, không đồng nghĩa với việc đã nghiệm thu toàn bộ dữ liệu HCRL.

## 7. Các vấn đề và phát hiện

Trong lần kiểm thử ban đầu, C3 phát hiện bốn trường hợp dữ liệu biên chưa được pipeline xử lý theo kết quả mong đợi.

Sau khi nhóm B2 cập nhật mã nguồn, C3 đã thực hiện kiểm thử lại và cả bốn trường hợp đều PASS.

| Mã finding | Thành phần | Nội dung phát hiện | Kết quả ban đầu | Kết quả kiểm thử lại | Trạng thái |
|---|---|---|---|---|---|
| C3-F01 | `validate_row()` | Payload byte dạng thập phân (`12.5`) vẫn được chấp nhận | FAIL | PASS | Đã xử lý và kiểm thử lại |
| C3-F02 | `validate_row()` | DLC kiểu boolean (`True`) vẫn được chấp nhận | FAIL | PASS | Đã xử lý và kiểm thử lại |
| C3-F03 | `extract_payload()` | Payload byte vượt giới hạn (`256`) không bị từ chối như mong đợi | FAIL | PASS | Đã xử lý và kiểm thử lại |
| C3-F04 | `PreprocessingPipeline.fit()` | Timestamp không hữu hạn (`inf`) không bị từ chối như mong đợi | FAIL | PASS | Đã xử lý và kiểm thử lại |

### 7.1. Các kiểm tra liên quan đã đạt yêu cầu

Theo kết quả kiểm thử đã ghi nhận:

- CSV parser từ chối timestamp không hữu hạn.
- TXT parser từ chối timestamp sai định dạng.
- Validator từ chối các giá trị payload byte không hợp lệ.
- Validator từ chối DLC có kiểu dữ liệu boolean.
- Hàm trích xuất payload từ chối byte vượt phạm vi.
- Pipeline từ chối timestamp không hữu hạn trong quá trình fit.
- Pipeline từ chối timestamp thiếu, không phải số hoặc không hữu hạn trong `transform()`.
- Parser từ chối dòng CSV dư/thiếu trường và vẫn xử lý đúng DLC nhỏ hơn 8.
- Transform trước khi fit phát sinh lỗi phù hợp.
- Kết quả transform trước và sau khi lưu, tải lại pipeline được giữ nhất quán.
- Các bài kiểm thử SHA-256 đạt yêu cầu.

### 7.2. Kết luận và hướng xử lý

Bốn findings được phát hiện trong lần kiểm thử ban đầu đã được nhóm B2 xử lý theo kết quả kiểm thử lại. Toàn bộ 31 bài kiểm thử C3 đều PASS.

Bộ kiểm thử hồi quy B2 baseline đạt 71/71 PASS; toàn bộ bộ test preprocessing hiện tại đạt 166/166 PASS. Trong phạm vi các bộ test này, không ghi nhận test thất bại.

Tuy nhiên, một số nội dung kỹ thuật khác vẫn đang chờ nhóm phụ trách hoặc reviewer xác nhận, được liệt kê tại Mục 9. Vì vậy, kết quả PASS của các bộ test hiện tại không được xem là xác nhận rằng tất cả vấn đề kỹ thuật liên quan đến pipeline đã được giải quyết.

C3 đã hoàn thành việc ghi nhận kết quả kiểm thử, tạo test log, acceptance summary và artifact hash manifest. Các kết quả được bàn giao cho reviewer A4 kiểm tra và xác nhận.

## 8. Kiểm tra tính toàn vẹn Artifact

Sử dụng thuật toán SHA-256 để tạo mã hash cho các tệp nguồn và tài liệu được lựa chọn.

Trong lần chạy acceptance script mới nhất ngày 04/12/2026, file `artifact_hashes.json` ghi nhận 6 artifacts, không có artifact bị thiếu.

**Danh sách artifact:**

| Artifact | Kích thước (bytes) |
|---|---:|
| `src/preprocessing/pipeline.py` | 32,815 |
| `src/preprocessing/feature_extraction.py` | 19,168 |
| `src/preprocessing/segment_utils.py` | 1,375 |
| `docs/preprocessing/schema_v1.md` | 5,743 |
| `docs/preprocessing/preprocessing_spec_v1.md` | 5,380 |
| `results/preprocessing/audits/validation_summary.json` | 4,999 |

Manifest ghi nhận các thông tin:

- Đường dẫn tương đối của tệp trong repository.
- Kích thước tệp theo byte.
- Mã SHA-256 tương ứng.
- Thời điểm tạo manifest theo UTC.

**Kết quả kiểm tra manifest mới nhất:**

| Hạng mục | Kết quả |
|---|---|
| Thuật toán | SHA-256 |
| Tổng số artifact | 6 |
| Artifact bị thiếu | 0 |
| Đường dẫn | Sử dụng đường dẫn tương đối |
| Trạng thái tạo manifest | Thành công |

**Mục đích:**

- Ghi nhận trạng thái nội dung của artifact tại thời điểm kiểm tra.
- Hỗ trợ so sánh để xác định tệp có bị thay đổi hay không.
- Hỗ trợ quản lý và truy xuất artifact trong quá trình nghiệm thu.

**Giới hạn:** SHA-256 chỉ hỗ trợ xác nhận tính đồng nhất ở cấp độ byte khi so sánh với digest đã ghi nhận. Nó không chứng minh artifact đúng về mặt kỹ thuật, có nguồn gốc xác thực hoặc đã được reviewer phê duyệt.

Các digest SHA-256 chi tiết được lưu trong `artifact_hashes.json`; bảng trên chỉ tóm tắt tên và kích thước của các artifact.

## 9. Hạn chế và các điểm cần xác nhận

Các hạn chế và nội dung còn chờ xác nhận:

1. **Phạm vi dữ liệu:** 31/31 test C3 sử dụng dữ liệu tổng hợp; chưa thay thế cho việc chạy preprocessing/nghiệm thu toàn bộ khoảng 17,55 triệu dòng HCRL.
2. **Chạy pipeline trên dữ liệu thực tế:** Chưa xác nhận có CLI chính thức để chạy toàn bộ pipeline trên dataset thực tế.
3. **Schema:** Tài liệu schema được cung cấp ghi 15 cột, trong khi `SCHEMA_COLS` trong code có 16 trường. Cần nhóm phụ trách schema xác nhận.
4. **CSV dư cột:** Parser hiện từ chối dòng CSV có số trường khác với `3 + DLC + 1`; cần B2 xác nhận quy tắc này khớp với dữ liệu nguồn trước khi merge.
5. **Train dataset rỗng:** Quy tắc xử lý tập dữ liệu train rỗng cần được xác nhận.
6. **Pipeline artifact version:** Cần xác nhận cơ chế kiểm tra version khi tải artifact pipeline.
7. **Định dạng file kết quả:** Acceptance summary, manifest và các log được chuẩn hóa UTF-8 không BOM, LF. Cần tạo lại manifest sau mỗi thay đổi nội dung artifact.
8. **PR #13:** Cần tag B2 để xác nhận đồng thuận với các thay đổi pipeline trước khi merge; hiện chưa có bằng chứng xác nhận trong repository.
9. **Hash contract:** `docs/blockchain/hash_contract.md` đã có Draft v0.2 đề xuất cho Giai đoạn 3, gồm `round_id`, `num_samples`, `nonce` và danh mục On-chain/Off-chain. Nội dung vẫn cần các nhóm liên quan xác nhận; chưa ghi nhận phê duyệt.

Các quyết định kỹ thuật đang chờ mentor hoặc nhóm phụ trách không được C3 tự ý kết luận.

Kết quả kiểm thử tự động không thay thế cho việc chạy và đánh giá preprocessing trên toàn bộ dữ liệu HCRL.

## 10. Kết quả nghiệm thu

| Hạng mục nghiệm thu | Trạng thái |
|---|---|
| Hoàn thiện bộ test C3 | Hoàn thành |
| Thực hiện kiểm thử C3 ban đầu | Hoàn thành – 27 PASS, 4 FAIL |
| Ghi nhận và phân loại findings | Hoàn thành – 4 findings |
| Kiểm thử lại sau khi B2 cập nhật pipeline | Hoàn thành – 31/31 PASS |
| Kiểm thử hồi quy B2 trước khi cập nhật pipeline | Hoàn thành – 71/71 PASS |
| Kiểm thử hồi quy B2 sau khi cập nhật pipeline | Hoàn thành – 71/71 PASS |
| Kiểm thử toàn bộ `tests/preprocessing` hiện tại | Hoàn thành – 166/166 PASS |
| Kiểm thử các trường hợp Timestamp trong `test_b1_gap.py` | Hoàn thành – 9/9 PASS |
| Kiểm tra các bài kiểm thử SHA-256 | Hoàn thành – PASS |
| Chạy script nghiệm thu tổng hợp | Hoàn thành – PASS |
| Lưu acceptance summary và C3 test log | Hoàn thành |
| Tạo artifact hash manifest | Hoàn thành – 6 artifacts, không thiếu artifact |
| Lưu B2 regression test log (71/71 PASS) | Hoàn thành |
| Lưu full preprocessing test log (166/166 PASS) | Hoàn thành |
| Chuẩn hóa đường dẫn tương đối trong artifact manifest | Hoàn thành |
| Chuẩn hóa đường dẫn môi trường Python trong test log | Đã triển khai |
| Xác minh UTF-8 không BOM và line ending LF | Hoàn thành |
| Kiểm tra timestamp hữu hạn trong `fit()` và `transform()` | Hoàn thành – có test hồi quy |
| Kiểm tra DLC < 8 và từ chối CSV dư cột | Hoàn thành – cần B2 xác nhận quy tắc schema |
| Xác nhận schema 15 cột và `SCHEMA_COLS` 16 trường | Chờ xác nhận |
| Bổ sung Draft v0.2 hash contract cho Giai đoạn 3 | Hoàn thành – nội dung đề xuất, chờ các nhóm xác nhận |
| Nhận xác nhận từ B2 về các thay đổi trong PR #13 | Chờ xác nhận |
| Reviewer A4 kiểm tra kết quả và bằng chứng | Chờ xác nhận |
| Hoàn tất nghiệm thu cuối cùng | Chờ reviewer A4 xác nhận |

**Các file log kiểm thử:**

- B2 regression test log (71/71 PASS): `results/c3/week03/b2_preprocessing_test_results.txt`.
- Full preprocessing test log (166/166 PASS): `results/c3/week03/preprocessing_test_results.txt`.

**Reviewer:** A4
**Ngày review:** Chưa xác nhận

### Kết luận

C3 đã hoàn thành các hoạt động kiểm thử theo phạm vi nhiệm vụ, bao gồm kiểm thử dữ liệu biên, ghi nhận và theo dõi xử lý bốn findings, kiểm thử hồi quy Pipeline B2 và tạo các artifact phục vụ nghiệm thu.

Kết quả kiểm thử C3 sau khi cập nhật đạt 31/31 PASS. Kiểm thử B2 baseline đạt 71/71 PASS; bộ kiểm thử `tests/preprocessing` hiện tại đạt 166/166 PASS. Riêng nhóm kiểm thử timestamp trong `test_b1_gap.py` đạt 9/9 PASS.

Acceptance Script ngày 04/12/2026 thực thi thành công với exit code 0, tạo manifest gồm 6 artifacts và không ghi nhận artifact bị thiếu.

Các kết quả và bằng chứng kiểm thử đã được chuẩn bị để bàn giao cho reviewer A4. Tuy nhiên, một số nội dung kỹ thuật vẫn đang chờ nhóm phụ trách xác nhận, đồng thời chưa có xác nhận nghiệm thu cuối cùng từ reviewer.

**Trạng thái hiện tại:** Đã hoàn thành hoạt động kiểm thử và chuẩn bị bằng chứng nghiệm thu; đang chờ xác nhận các nội dung còn tồn tại và reviewer A4 kiểm tra, phê duyệt nghiệm thu cuối cùng.
