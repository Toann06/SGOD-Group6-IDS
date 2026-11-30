# SGOD – B2 Data Preprocessing

**Tasks:** SGOD-P1-W01-B2 & SGOD-P1-W02-B2  
**Version:** v1.2 – Repository Integration  
**Dataset:** HCRL Car-Hacking Dataset

## 1. Phạm vi thực hiện

### Tuần 1

- Khảo sát cấu trúc dữ liệu CAN Bus.
- Xây dựng schema và label mapping.
- Chuẩn hóa nhãn R → 0 (Normal), T → 1 (Attack).
- Cung cấp 10 bản ghi mẫu từ 5 file dữ liệu.
- Kiểm chứng bản ghi mẫu với dữ liệu gốc.

### Tuần 2

- Xây dựng CAN CSV/TXT parser.
- Feature extraction gồm 18 frame features và 5 temporal features.
- Baseline A: 23 features.
- Baseline B: 22 features, loại bỏ CAN ID thô.
- Chia train/validation/test theo thời gian và sử dụng purge để hạn chế data leakage.
- Loại shared-tail theo mặc định.
- Reset temporal features tại ranh giới source, split và segment.
- Kiểm tra scaler chỉ fit trên train.
- Kiểm tra schema, label provenance và data leakage.

## 2. Cấu trúc thư mục

```text
src/preprocessing/          Core preprocessing modules
src/preprocessing/tools/    Dataset verification and audit tools
tests/preprocessing/        Automated tests
data/samples/b2/            Week 1 sample dataset
docs/preprocessing/         Technical specifications
reports/b2/week01/          Week 1 reports
reports/b2/week02/          Week 2 reports
results/preprocessing/      Audit and validation evidence
```

## 3. Cài đặt

Khuyến nghị Python 3.10.

Chạy các lệnh từ thư mục gốc repository:

```bash
python -m pip install -r requirements_w02_b2.txt
```

## 4. Chuẩn bị dataset

Dataset gốc không được đưa lên GitHub.

Đặt các file sau trong `data/raw/` hoặc sử dụng biến môi trường `SGOD_DATA_DIR` để chỉ định thư mục chứa dữ liệu:

- DoS_dataset.csv
- Fuzzy_dataset.csv
- gear_dataset.csv
- RPM_dataset.csv
- normal_run_data.txt

Ví dụ trên Windows CMD:

```cmd
set "SGOD_DATA_DIR=D:\path\to\dataset"
```

Trên Linux/macOS:

```bash
export SGOD_DATA_DIR=/path/to/dataset
```

## 5. Hướng dẫn kiểm thử

### Kiểm tra cú pháp

```bash
python -m compileall -q src/preprocessing tests/preprocessing
```

### Unit tests

```bash
python -m pytest tests/preprocessing -v -rs
```

### Kiểm tra bài làm tuần 1

```bash
python -m src.preprocessing.tools.validate_sample_10
python -m src.preprocessing.tools.verify_source
```

### Kiểm thử trên dữ liệu thật

```bash
python -m src.preprocessing.tools.check_parser_1000
python -m src.preprocessing.tools.smoke_test_real_data
python -m src.preprocessing.tools.audit_multi_csv_streaming
python -m src.preprocessing.tools.audit_b1_segments
```

## 6. Kết quả kiểm thử sau tái cấu trúc

- Unit tests: 71/71 PASS.
- Week 1 sample verification: 10/10 PASS.
- Smoke test: PASS.
- TXT parsing: 100/100 hợp lệ.
- Leakage audit: 200.000 bản ghi, PASS trong phạm vi mẫu.
- Cross-file observation overlap: không phát hiện trùng lặp trong 6 cặp được kiểm tra trên mẫu.
- Full gap/shared-tail audit: 16.569.475 bản ghi CSV.
- Shared-tail: 891.068 bản ghi/file.
- Segment mismatch: 0.
- Shared-tail attack rows: 0.

Kết quả audit được lưu trong `results/preprocessing/audits/`.

## 7. Tài liệu kỹ thuật

- [Week 1 Schema](schema_v1.md)
- [Schema Alignment](schema_alignment_v1.md)
- [Feature Extraction Specification](feature_extraction_spec_v1.md)
- [Preprocessing Specification](preprocessing_spec_v1.md)
- [Split Strategy Specification](split_strategy_spec_v1.md)
- [Week 1 Report](../../reports/b2/week01/README.md)
- [Week 2 Final Review](../../reports/b2/week02/FINAL_REVIEW_v1.1.md)

## 8. Review và giới hạn

B1 đã review commit c125781 và đồng ý DEC-002, DEC-005, DEC-007.

Phiên bản v1.2 tái cấu trúc mã nguồn và tích hợp bài làm tuần 1, tuần 2 theo cấu trúc repository chung. Cần reviewer xác nhận lại phiên bản tích hợp.

Các giới hạn:

- Leakage audit trên 200.000 bản ghi không đại diện cho toàn bộ dataset.
- Full gap/shared-tail audit không đồng nghĩa với full-dataset leakage audit.
- Scaler audit trên dữ liệu thật kiểm tra feature inter_arrival_time.
- Baseline B loại CAN ID thô nhưng vẫn có feature thời gian phụ thuộc CAN ID.
- Số mẫu attack trong validation của Gear và RPM còn hạn chế.
- Chưa xác nhận tích hợp end-to-end với toàn bộ hệ thống SGOD.

## 9. Trạng thái bàn giao

- Implementation: Completed.
- Local verification: Passed within tested scope.
- Repository integration: Pending final review.
- Pull Request: Pending submission.

## 10. Verification history

- Original W02-B2 review: commit c125781.
- Historical reports and logs are retained for traceability.
- Post-restructure unit test evidence:
  results/preprocessing/validation/integration_test_results.txt
- Smoke test, multi-CSV sample audit and B1 segment audit
  were rerun after repository restructuring.
- Other historical audit results were retained from v1.1.