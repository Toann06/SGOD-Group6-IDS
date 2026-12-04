# C3-W03 — Kiểm thử nghiệm thu Pipeline tiền xử lý

## 1. Mục tiêu

Thực hiện kiểm thử pipeline tiền xử lý dữ liệu do nhóm B2 xây dựng nhằm:

- Kiểm tra khả năng xử lý dữ liệu đầu vào.
- Phát hiện lỗi tại các trường hợp biên và dữ liệu không hợp lệ.
- Kiểm tra khả năng lưu và tải lại pipeline.
- Ghi nhận kết quả kiểm thử và bằng chứng thực thi.
- Kiểm tra tính toàn vẹn của các tệp artifact bằng thuật toán SHA-256.

C3 thực hiện kiểm thử độc lập, không tự ý thay đổi logic xử lý của nhóm B2.

## 2. Yêu cầu môi trường

Sử dụng môi trường Python của dự án.

Các thư viện cần thiết:

- pandas
- numpy
- pytest

Nếu chưa cài đặt pytest, chạy:

```bash
pip install pytest
```

## 3. Chạy bộ kiểm thử C3

Thực hiện lệnh sau tại thư mục gốc của repository:

```bash
python -m pytest tests/unit/data_validation -v
```

Lệnh này chạy các trường hợp kiểm thử được xây dựng riêng cho nhiệm vụ C3.

## 4. Tạo kết quả nghiệm thu

Sau khi chạy kiểm thử, thực hiện:

```bash
python scripts/data_validation/run_c3_acceptance.py
```

Script sẽ tự động:

1. Chạy bộ kiểm thử C3.
2. Ghi lại kết quả chạy test.
3. Tính mã SHA-256 của các tệp nguồn và tài liệu được cấu hình.
4. Tạo báo cáo tổng hợp kết quả nghiệm thu.

Có thể bổ sung một artifact khác vào danh sách kiểm tra hash:

```bash
python scripts/data_validation/run_c3_acceptance.py --hash results/preprocessing/audits/validation_summary.json
```

Đường dẫn bổ sung phải tồn tại trong project.

## 5. Thư mục lưu kết quả

Các kết quả được lưu tại:

```text
results/c3/week03/
├── acceptance_summary.json
├── test_results.txt
└── artifact_hashes.json
```

Ý nghĩa các tệp:

| Tệp | Nội dung |
|---|---|
| `acceptance_summary.json` | Trạng thái tổng hợp của lần chạy kiểm thử |
| `test_results.txt` | Log chi tiết của pytest, bao gồm stdout và stderr |
| `artifact_hashes.json` | Danh sách artifact, kích thước và mã SHA-256 |

## 6. Nguyên tắc xử lý kết quả

- **PASS:** Trường hợp kiểm thử đáp ứng kết quả mong đợi.
- **FAIL:** Trường hợp kiểm thử không đáp ứng kết quả mong đợi; cần kiểm tra nguyên nhân và ghi nhận finding.
- Không thay đổi kết quả mong đợi chỉ để làm cho test chuyển thành PASS.
- Không tự ý sửa code B2 khi chưa có sự thống nhất với nhóm phụ trách.
- Các vấn đề chưa có quyết định kỹ thuật cần được ghi nhận để chuyển reviewer hoặc mentor xem xét.

## 7. Lưu ý

- Bộ test hiện tại sử dụng dữ liệu tổng hợp để kiểm tra các trường hợp cụ thể.
- Kết quả của bộ test không đồng nghĩa với việc toàn bộ dataset HCRL đã được xử lý và nghiệm thu.
- SHA-256 dùng để kiểm tra tính đồng nhất ở cấp độ byte của tệp, không chứng minh tính chính xác của dữ liệu hoặc thuật toán.
- Chỉ tải các artifact pickle từ nguồn đáng tin cậy.
- Cần kiểm tra lại đường dẫn các tệp schema và specification trong script trước khi chạy.