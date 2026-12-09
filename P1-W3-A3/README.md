# SGOD-P1-W03-A3 — Đối chiếu nhãn, chuẩn hóa đặc tả chia tập và khung đánh giá Giai đoạn 2 (`V1.1`)

- **Học phần / Dự án:** Đề tài Nghiên cứu Khoa học SGOD (`FL-BC-IDS` — Hệ thống phát hiện xâm nhập trên mạng CAN ô tô sử dụng Học liên kết và Chuỗi khối)
- **Nhóm thực hiện:** Nhóm 6 — Trường Đại học Giao thông Vận tải TP.HCM (UTH)
- **Vai trò & Phụ trách:** A3 — Nguyễn Quốc Việt (`SGOD-P1-W03-A3`)
- **Phiên bản gói bàn giao:** `V1.1` (Giai đoạn 1 — Tuần 3, hợp nhất cổng bảo vệ đối chứng & kiểm toán artifact `.npz` từ bản nháp `v0.1`)
- **Yêu cầu môi trường:** Python 3.10+ (lõi đánh giá chỉ dùng thư viện chuẩn — zero external dependencies; kiểm toán `.npz` A2 chạy độc lập read-only bằng NumPy `allow_pickle=False`)

## 1. Mục tiêu và Phạm vi Tuần 3

Gói bàn giao `SGOD-P1-W03-A3 V1.1` hoàn thiện 5 hạng mục cốt lõi chuẩn bị cho Giai đoạn 2 (Baseline ML/DL & Federated Learning):

1. **Đối chiếu hợp đồng nhãn và Schema kép (`Dual-Schema`):** Đồng bộ giữa `1.0.0` (HCRL CAN-Intrusion 5 lớp: `Normal=0`, `DoS=1`, `Fuzzy=2`, `Gear=3`, `RPM=4` và chiếu nhị phân `Normal=0`, `Attack=1`) với `0.1.0-mock` (`A1 V2.2`, `A2 v2.1`, `A4 V1.1`), ánh xạ đầy đủ 4 cấu hình đặc trưng (`18 / 23 / 22 / 10` cột), loại trừ 12 cột rò rỉ dữ liệu và bắt buộc khai báo `class_order` tường minh.
2. **Kiểm toán trực tiếp artifact `.npz` của `A2 v2.1`:** Đọc trực tiếp `16` mảng tensor trên `3` tệp `.npz` (`allow_pickle=False`), xác minh `100%` hữu hạn, khớp metadata và ghi nhận phát hiện `y_val`/`y_test` synthetic chỉ có lớp `[0]` tại [a2_artifact_audit.json](results/w03_a3/a2_artifact_audit.json).
3. **Đóng khoảng trống triển khai chia tập thời gian có vùng đệm (`purged_temporal_split`):** Khắc phục 2 hạng mục tồn đọng từ Tuần 2 (`temporal_split_status`, `purge_gap_status`), tích hợp tỷ lệ `70 / 15 / 15` kèm vùng đệm `1%`, chính sách `shared_tail_policy` (`exclude` / `isolate` / `keep`) và cảnh báo tự động `K2_WARNING` theo phát hiện `K2` của `B1 W03`.
4. **Chuẩn hóa chỉ số đánh giá, cổng bảo vệ và khung đánh giá Giai đoạn 2 (`Phase2Evaluator` & `MetricsLogger`):** Hỗ trợ đầy đủ nhóm chỉ số phân loại (`Macro-F1`, `Weighted-F1`, `Accuracy`, `Benign FPR`, `FNR`, `Average Precision`, `ROC-AUC`), đánh giá phân tầng nguồn gốc nhãn (`observed` / `observed_flag` so với `inferred` / `inferred_from_source`), tách riêng 3 thành phần độ trễ (`ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms` theo `A4 P5`), tổng hợp đa hạt giống (`[42, 43, 44]`), cùng các cổng bảo vệ chặt (`checkpoint_frozen=True` cho tập `test`, chặn `origin="REAL"` trong Tuần 3, kiểm định so sánh công bằng `are_runs_comparable()` theo thứ tự `sample_ids` và `split_manifest_sha256` 64-hex).
5. **Cấu trúc thư mục không xung đột khi gộp vào kho nhóm `Toann06/SGOD-Group6-IDS`:** Toàn bộ mã nguồn được đặt trong không gian tên riêng `training/w03_a3/`, `configs/w03_a3/`, `tests/w03_a3/`, `results/w03_a3/`, `docs/w03_a3/`, `reports/a3/week03/`, tránh xung đột tuyệt đối với `src/` của A2 và B1–B3.

## 2. Cấu trúc gói bàn giao

```text
P1-W3-A3/
├── README.md
├── SHA256SUMS.txt
├── configs/w03_a3/
│   └── experiment_config.json
├── docs/w03_a3/
│   ├── SGOD_A3_W03_Eval_Framework_V1.1.png
│   ├── SGOD_A3_W03_Eval_Framework_V1.1.puml
│   └── SGOD_A3_W03_Eval_Framework_V1.1.svg
├── reports/a3/week03/
│   ├── Bao_cao_A3_W03_NguyenQuocViet_V1.1.docx
│   ├── Bao_cao_A3_W03_NguyenQuocViet_V1.1.md
│   └── Bao_cao_A3_W03_NguyenQuocViet_V1.1.pdf
├── results/w03_a3/
│   ├── a2_artifact_audit.json
│   ├── comparison_table_mock.csv
│   ├── phase2_eval_smoke_report.json
│   ├── purged_split_manifest_mock.json
│   └── test_results.txt
├── tests/w03_a3/
│   ├── __init__.py
│   └── test_w03_a3_evaluation.py
└── training/w03_a3/
    ├── __init__.py
    ├── config_loader.py
    ├── data_split_protocol.py
    ├── evaluation_metrics.py
    ├── fedavg_demo.py
    └── phase2_evaluator.py
```

## 3. Danh mục tài liệu và tệp chính

- **Báo cáo kỹ thuật (`V1.1`):**
  - [Bao_cao_A3_W03_NguyenQuocViet_V1.1.pdf](reports/a3/week03/Bao_cao_A3_W03_NguyenQuocViet_V1.1.pdf) (12 trang, bản nộp chính thức)
  - [Bao_cao_A3_W03_NguyenQuocViet_V1.1.docx](reports/a3/week03/Bao_cao_A3_W03_NguyenQuocViet_V1.1.docx) (bản Word chỉnh sửa)
  - [Bao_cao_A3_W03_NguyenQuocViet_V1.1.md](reports/a3/week03/Bao_cao_A3_W03_NguyenQuocViet_V1.1.md) (mã nguồn Markdown)
- **Sơ đồ khung đánh giá Giai đoạn 2 (`V1.1`):**
  - [SGOD_A3_W03_Eval_Framework_V1.1.png](docs/w03_a3/SGOD_A3_W03_Eval_Framework_V1.1.png) (`2700x1875 px`), [SGOD_A3_W03_Eval_Framework_V1.1.svg](docs/w03_a3/SGOD_A3_W03_Eval_Framework_V1.1.svg), [SGOD_A3_W03_Eval_Framework_V1.1.puml](docs/w03_a3/SGOD_A3_W03_Eval_Framework_V1.1.puml)
- **Cấu hình thực nghiệm trung tâm:**
  - [experiment_config.json](configs/w03_a3/experiment_config.json)
- **Bằng chứng kiểm thử, kiểm toán A2 và chạy thử (Smoke Test):**
  - [test_results.txt](results/w03_a3/test_results.txt) (`41/41` ca kiểm thử đơn vị Đạt)
  - [a2_artifact_audit.json](results/w03_a3/a2_artifact_audit.json) (`16/16` mảng `.npz` của `A2 v2.1`)
  - [purged_split_manifest_mock.json](results/w03_a3/purged_split_manifest_mock.json)
  - [phase2_eval_smoke_report.json](results/w03_a3/phase2_eval_smoke_report.json)
  - [comparison_table_mock.csv](results/w03_a3/comparison_table_mock.csv)
- **Kiểm chứng toàn vẹn tệp:**
  - [SHA256SUMS.txt](SHA256SUMS.txt)

## 4. Hướng dẫn chạy kiểm thử và kiểm chứng

Chạy trực tiếp từ thư mục gốc `P1-W3-A3/` (hoặc thư mục gốc của kho `SGOD-Group6-IDS` sau khi gộp nhánh PR):

```bash
# 1. Chạy toàn bộ 41 kiểm thử đơn vị
python -B -m unittest discover -s tests/w03_a3 -v

# 2. Chạy kiểm chứng chia tập thời gian có vùng đệm (purged_temporal_split)
python -B training/w03_a3/data_split_protocol.py

# 3. Chạy kiểm chứng khung đánh giá Giai đoạn 2 (Phase2Evaluator + MetricsLogger)
python -B training/w03_a3/phase2_evaluator.py
```

## 5. Khuyến nghị tích hợp vào GitHub (`Toann06/SGOD-Group6-IDS`)

1. Tạo nhánh tính năng từ `main`, ví dụ: `feature/P1-W3-A3-eval-framework`.
2. Sao chép các thư mục `configs/w03_a3/`, `training/w03_a3/`, `tests/w03_a3/`, `results/w03_a3/`, `docs/w03_a3/`, `reports/a3/week03/` vào đúng vị trí tương ứng tại gốc repository.
3. Chạy lại lệnh kiểm thử `python -B -m unittest discover -s tests/w03_a3 -v` để xác nhận `41/41` đạt trên môi trường CI trước khi mở Pull Request.

## 6. Ghi chú phạm vi dữ liệu và quyết định chờ chốt

- Toàn bộ kết quả chạy thử trong `results/w03_a3/` được sinh trên **dữ liệu tổng hợp giả lập** (`is_mock_or_sample: true`) nhằm xác minh tính đúng đắn của thuật toán chia tập, cơ chế chống rò rỉ dữ liệu, cổng kiểm định đối chứng và giao diện đo lường; tuyệt đối không sử dụng làm số liệu hiệu năng thực nghiệm trên dữ liệu HCRL thật.
- Các quyết định kỹ thuật còn mở cần Giảng viên hướng dẫn (Mentor) và toàn nhóm phê duyệt trước khi huấn luyện Giai đoạn 2 (`D-01`, `D-02`, `DEC-002`, `DEC-003`, `DEC-004`, `DEC-005`, `DEC-007`, `DEC-008`) được liệt kê đầy đủ tại trường `pending_decisions` trong [experiment_config.json](configs/w03_a3/experiment_config.json) và Chương 6 của báo cáo.
