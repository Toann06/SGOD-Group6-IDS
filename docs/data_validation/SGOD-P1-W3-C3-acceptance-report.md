# SGOD-P1-W03-C3 — Báo cáo kiểm thử và nghiệm thu Pipeline

## 1. Thông tin nhiệm vụ

| Hạng mục | Nội dung |
|---|---|
| Mã nhiệm vụ | SGOD-P1-W03-C3 |
| Tên nhiệm vụ | Kiểm thử lỗi pipeline, lập log nghiệm thu và kiểm tra artifact hash |
| Người phụ trách | C3 |
| Reviewer đề xuất | A4 |
| Yêu cầu liên quan | REQ-03 |

**Trạng thái:** Đã hoàn thành kiểm thử C3, kiểm thử hồi quy B2 sau cập nhật và tạo acceptance artifacts. Chờ reviewer A4 kiểm tra và xác nhận nghiệm thu cuối cùng.

## 2. Mục tiêu

Nhiệm vụ nhằm kiểm tra pipeline tiền xử lý dữ liệu do nhóm B2 cung cấp, tập trung vào các trường hợp dữ liệu lỗi, dữ liệu biên và khả năng tái lập kết quả.

Các mục tiêu cụ thể:

- Kiểm tra khả năng phát hiện và xử lý dữ liệu đầu vào không hợp lệ.
- Kiểm tra tính nhất quán giữa các phương thức đọc dữ liệu.
- Kiểm tra các trường hợp liên quan đến timestamp, DLC và payload.
- Kiểm tra khả năng lưu và tải lại pipeline.
- Ghi nhận kết quả thực thi và các lỗi phát hiện được.
- Tạo danh sách mã SHA-256 để hỗ trợ kiểm tra tính toàn vẹn của artifact.

C3 chỉ thực hiện kiểm thử và ghi nhận kết quả, không tự ý thay đổi logic tiền xử lý của B2.

## 3. Đầu vào và các thành phần phụ thuộc

Các thành phần được sử dụng:

- Pipeline tiền xử lý từ nhóm B2.
- Module trích xuất đặc trưng.
- Module xử lý segment và timestamp.
- Schema dữ liệu và tài liệu đặc tả từ W01–W02.
- Dữ liệu tổng hợp dùng cho các trường hợp kiểm thử khi cần thiết.

**Phạm vi dữ liệu:** Bộ kiểm thử C3 hiện tại sử dụng dữ liệu tổng hợp. Chưa thực hiện nghiệm thu toàn bộ dataset HCRL.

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

Các trường hợp trên được sử dụng để kiểm tra hành vi của pipeline. Kết quả thực tế được ghi nhận tại mục 6.

## 5. Quy trình thực thi

### 5.1. Chạy bộ kiểm thử C3

```bash
python -m pytest tests/unit/data_validation -v
```

### 5.2. Tạo báo cáo nghiệm thu và artifact hash

```bash
python scripts/data_validation/run_c3_acceptance.py
```

### 5.3. Chạy bộ kiểm thử hồi quy B2

```bash
python -m pytest tests/preprocessing -v
```

Mục đích là kiểm tra xem các chức năng tiền xử lý hiện có có tiếp tục đáp ứng các kiểm thử hồi quy sau khi B2 cập nhật mã nguồn hay không.

### 5.4. Lưu bằng chứng

Các kết quả được lưu tại:

```text
results/c3/week03/
├── acceptance_summary.json
├── test_results.txt
└── artifact_hashes.json
```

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
- Hệ điều hành: Windows
- Python: 3.12.8
- pytest: 9.2.0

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
- Hệ điều hành: Windows
- Python: 3.12.8
- pytest: 9.2.0

**Kết quả trước khi B2 cập nhật mã nguồn:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 71 |
| Thành công (PASS) | 71 |
| Thất bại (FAIL) | 0 |
| Cảnh báo (WARNING) | 1 |
| Thời gian thực thi | 13.19 giây |

**Kết quả sau khi B2 cập nhật mã nguồn:**

| Kết quả | Số lượng |
|---|---:|
| Tổng số test | 71 |
| Thành công (PASS) | 71 |
| Thất bại (FAIL) | 0 |
| Cảnh báo (WARNING) | 1 |
| Thời gian thực thi | 2.90 giây |

**Trạng thái:** PASS

Toàn bộ 71 bài kiểm thử hồi quy đều đạt yêu cầu sau khi nhóm B2 cập nhật pipeline tiền xử lý.

Các kiểm thử tiếp tục xác nhận những chức năng hiện có như:

- Kiểm tra schema và ánh xạ nhãn.
- Kiểm tra DLC và payload.
- Kiểm tra thứ tự timestamp và ranh giới segment.
- Kiểm tra trích xuất đặc trưng.
- Kiểm tra rò rỉ dữ liệu giữa các tập train, validation và test.
- Kiểm tra tính tái lập của quá trình chia dữ liệu.

Cảnh báo được ghi nhận từ plugin AnyIO liên quan đến API `CallSpec2` của pytest. Cảnh báo không ảnh hưởng đến kết quả kiểm thử.

**Kết luận:** Không phát hiện lỗi hồi quy trong 71 bài kiểm thử sau khi B2 cập nhật mã nguồn pipeline.

### 6.3. Kiểm thử script nghiệm thu C3

**Lệnh thực thi:**

```bash
python scripts/data_validation/run_c3_acceptance.py
```

**Trạng thái:** PASS

Acceptance script đã chạy thành công, với các thông tin được ghi nhận trong `acceptance_summary.json`:

| Hạng mục | Kết quả |
|---|---|
| Task | SGOD-P1-W03-C3 |
| Test suite | tests/unit/data_validation |
| Status | PASS |
| Pytest exit code | 0 |
| Tổng số test | 31 |
| Test log | Đã tạo |
| Hash manifest | Đã tạo |

Các artifact được tạo tại `results/c3/week03/`:

- `acceptance_summary.json`: Tóm tắt trạng thái chạy kiểm thử.
- `test_results.txt`: Log thực thi pytest.
- `artifact_hashes.json`: Danh sách SHA-256 của các artifact được lựa chọn.

Kết quả trong `test_results.txt` xác nhận 31 tests passed, 0 failed và 1 warning. Thời gian thực thi của lần chạy acceptance script là 1.24 giây.

### 6.4. Tổng kết kết quả kiểm thử

| Hạng mục | Kết quả |
|---|---|
| C3 data validation tests ban đầu | 27 PASS, 4 FAIL |
| C3 data validation tests sau cập nhật | 31/31 PASS |
| B2 regression tests trước cập nhật | 71/71 PASS |
| B2 regression tests sau cập nhật | 71/71 PASS |
| SHA-256 unit tests | PASS |
| Acceptance script | PASS |
| Acceptance summary | Đã tạo |
| Test log | Đã tạo |
| Artifact hash manifest | Đã tạo, ghi nhận 6 artifacts |

**Kết luận:** Các bài kiểm thử C3 và kiểm thử hồi quy B2 đều đạt yêu cầu sau khi pipeline được cập nhật. Không phát hiện lỗi trong phạm vi 102 bài kiểm thử của hai bộ test ở lần kiểm thử lại tương ứng.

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

- CSV parser từ chối timestamp không hữu hạn.
- TXT parser từ chối timestamp sai định dạng.
- Validator từ chối các giá trị payload byte không hợp lệ.
- Validator từ chối DLC có kiểu dữ liệu boolean.
- Hàm trích xuất payload từ chối byte vượt phạm vi.
- Pipeline từ chối timestamp không hữu hạn trong quá trình fit.
- Transform trước khi fit phát sinh lỗi phù hợp.
- Kết quả transform trước và sau khi lưu, tải lại pipeline được giữ nhất quán.
- Các bài kiểm thử SHA-256 đạt yêu cầu.

### 7.2. Kết luận và hướng xử lý

Bốn findings được phát hiện trong lần kiểm thử ban đầu đã được nhóm B2 xử lý. Kết quả kiểm thử lại cho thấy toàn bộ 31 bài kiểm thử C3 đều PASS.

Bộ kiểm thử hồi quy B2 sau cập nhật cũng đạt 71/71 PASS. Do đó, không phát hiện lỗi hồi quy trong phạm vi bộ test hiện có.

C3 đã hoàn thành việc ghi nhận kết quả kiểm thử, tạo test log, acceptance summary và artifact hash manifest. Các kết quả được bàn giao cho reviewer A4 kiểm tra và xác nhận.

## 8. Kiểm tra tính toàn vẹn Artifact

Sử dụng SHA-256 để tạo mã hash cho các tệp nguồn và tài liệu được lựa chọn.

File `artifact_hashes.json` ghi nhận 6 artifacts:

| Artifact | Kích thước (bytes) |
|---|---:|
| `pipeline.py` | 32,525 |
| `feature_extraction.py` | 19,691 |
| `segment_utils.py` | 1,403 |
| `schema_v1.md` | 5,974 |
| `preprocessing_spec_v1.md` | 5,546 |
| `validation_summary.json` | 5,142 |

Thông tin được lưu trong manifest:

- Đường dẫn tệp.
- Kích thước tệp theo byte.
- Mã SHA-256.

Mục đích:

- Ghi nhận trạng thái nội dung của artifact tại thời điểm kiểm tra.
- Hỗ trợ so sánh để xác định tệp có bị thay đổi hay không.
- Hỗ trợ quản lý và truy xuất artifact trong quá trình nghiệm thu.

**Giới hạn:** SHA-256 chỉ xác nhận tính đồng nhất ở cấp độ byte khi so sánh với digest đã ghi nhận. Nó không chứng minh artifact đúng về mặt kỹ thuật, có nguồn gốc xác thực hoặc đã được reviewer phê duyệt.

## 9. Hạn chế và các điểm cần xác nhận

1. Bộ test C3 hiện sử dụng dữ liệu tổng hợp, chưa thay thế cho việc nghiệm thu toàn bộ dataset HCRL.
2. Chưa xác nhận có CLI chính thức để chạy toàn bộ pipeline trên dataset thực tế.
3. Tài liệu schema được cung cấp ghi 15 cột, trong khi `SCHEMA_COLS` trong code có 16 trường. Cần nhóm phụ trách schema xác nhận.
4. Quy tắc xử lý các trường CSV dư cần được xác nhận.
5. Quy tắc xử lý tập dữ liệu train rỗng cần được xác nhận.
6. Cần xác nhận cơ chế kiểm tra version khi tải artifact pipeline.
7. Các quyết định kỹ thuật đang chờ mentor hoặc nhóm phụ trách không được C3 tự ý kết luận.

## 10. Kết quả nghiệm thu

| Hạng mục nghiệm thu | Trạng thái |
|---|---|
| Hoàn thiện bộ test C3 | Hoàn thành |
| Thực hiện kiểm thử C3 ban đầu | Hoàn thành – 27 PASS, 4 FAIL |
| Ghi nhận và phân loại findings | Hoàn thành – 4 findings |
| Kiểm thử lại sau khi B2 cập nhật pipeline | Hoàn thành – 31/31 PASS |
| Kiểm thử hồi quy B2 trước khi cập nhật pipeline | Hoàn thành – 71/71 PASS |
| Kiểm thử hồi quy B2 sau khi cập nhật pipeline | Hoàn thành – 71/71 PASS |
| Kiểm tra các bài kiểm thử SHA-256 | Hoàn thành – PASS |
| Chạy script nghiệm thu tổng hợp | Hoàn thành – PASS |
| Lưu acceptance summary và test log | Hoàn thành |
| Tạo artifact hash manifest | Hoàn thành – 6 artifacts |
| Gửi kết quả cho reviewer A4 | Chờ xác nhận |
| Hoàn tất nghiệm thu cuối cùng | Chờ reviewer A4 xác nhận |

**Reviewer:** A4

**Ngày review:** Chưa xác nhận

**Kết luận:** C3 đã hoàn thành các hoạt động kiểm thử theo phạm vi nhiệm vụ, ghi nhận và theo dõi xử lý bốn findings, kiểm thử lại thành công sau khi B2 cập nhật pipeline, thực hiện kiểm thử hồi quy và tạo đầy đủ các artifact phục vụ nghiệm thu. Kết quả hiện tại được chuyển cho reviewer A4 kiểm tra và xác nhận nghiệm thu cuối cùng.