# A2 – INPUT TENSOR SANITY CHECK README (`REQ-01`)

- **Nhiệm vụ:** Kiểm tra tính hợp lệ, cấu trúc, kiểu dữ liệu (`dtype`), kích thước (`shape`), tính hữu hạn (`NaN`/`±Inf`), nhất quán `FEATURE_ORDER` và tính tái lập của Input Tensor đầu ra từ pipeline tiền xử lý A2 (`0.1.0-mock` và `Schema 1.0.0`).
- **Đơn vị thực hiện:** Vị trí `A2` *(Nhóm A – Đặc tả Dữ liệu Đầu vào & Kiểm định Tensor)* | **Phản biện:** `A3` (Kỹ thuật), `A1` (Kiến trúc) | **REQ:** `REQ-01`
- **Phiên bản module Sanity Check:** `1.1.1-sanity` (`Đã xác minh 03/12/2026`: `89 PASS / 0 FAIL / 2 SKIP` độc lập, `98 PASS / 0 FAIL / 1 SKIP` với `P1-W3-C1`, `19/19` Sanity Check tests, `79/79` toàn bộ test suite, `reproducible: true`)

---

## 1. Mục đích và Phạm vi

- **Làm:** Kết nối trực tiếp vào hai luồng tiền xử lý thực tế trong `src/a2_input_spec/preprocessing.py` (`IDSPreprocessingPipeline` cho `0.1.0-mock`, và `run_integrated_v1_pipeline` / `transform_normalized_batch` cho `Schema 1.0.0`), xuất tensor `X`, `y`, kiểm tra toàn diện cấu trúc & giá trị tensor, kiểm tra tương thích ngược artifact cũ, chạy probe lỗi có kiểm soát (NaN, Inf, sai shape, sai dtype, thiếu/dư/lệch cột, rò rỉ nhãn), và lưu artifact tensor phiên bản hóa + log bằng chứng.
- **Không làm:** Không huấn luyện mô hình IDS chính thức, không báo cáo chỉ số Accuracy/F1 của mô hình, không sửa dữ liệu gốc và không ghi đè artifact `artifacts/mock_*_pipeline.*` của vòng trước.

---

## 2. Dependencies & Môi trường Đã Xác minh

| Thành phần | Phiên bản đã xác minh |
|---|---|
| Python | `3.13.9` (`win32`, Python >= 3.10 khuyến nghị) |
| `numpy` | `2.3.5` |
| `pandas` | `2.3.3` |
| `scikit-learn` | `1.7.2` |
| `joblib` | `1.5.2` |
| `pytest` | `8.4.2` |
| `python-docx` *(tạo báo cáo Word)* | `1.2.0` |

Cài đặt dependencies chuẩn:
```bash
cd A2_IDS_INPUT_SPEC
pip install -r requirements.txt
```

---

## 3. Đầu vào (Inputs) & Trạng thái Mock / Real Data

1. **Dữ liệu `MOCK DATA` (`0.1.0-mock`):** Sinh tái lập bởi `src/a2_input_spec/mock_data.py` (`seed=42`, `600` mẫu, gồm 3 cột leakage và 6 dòng thiếu chủ đích).
2. **Dữ liệu tổng hợp chuẩn B1/B2 (`SYNTHETIC_B1_B2`, `Schema 1.0.0`):** Chuỗi CAN 18 cột chuẩn hóa (`payload_encoding="hex"`) cho 3 profile `hcrl_frame_18` (`18` chiều), `b2_baseline_a_23` (`23` chiều), `b2_baseline_b_22` (`22` chiều) và chuỗi 3D tùy chọn `(B_seq, 4, 22)`.
3. **Fixture chuẩn hóa B1 (`B1_FIXTURE_12_ROWS`):** Đã nhúng sẵn 5 tệp `.normalized.csv` trong `./tests/fixtures/b1_preprocess_fixture/` (tổng `12` dòng) để gói độc lập chạy được ngay 7/7 lệnh (vẫn tự động ưu tiên repo anh em `../SGOD-P1-W02-B1/...` hoặc `--b1-fixture-dir` nếu truyền).
4. **Đầu ra Pipeline Nhóm C (`C1 c1_cleaner.py` → `C2 v0.3.0 / c2_week2.py`, `GROUP_C_C1_C2`, mốc `04/12`):** Truyền qua `--c1-c2-output <file_or_dir>` (hỗ trợ thư mục chứa cặp `X.npy` + `y.npy` kèm `report.json` tùy chọn, `.npz` không kèm `.meta.json`, `.csv` G2, `.parquet`, và `.csv` chuẩn hóa G1 16–18 cột qua `adapt_normalized_to_features()`; bắt buộc dùng `--task-mode`/`--num-classes` hoặc metadata hợp đồng tường minh thay vì suy ngược `max(y)+1`) để kiểm định `INP-08` và phát hiện bất thường `72 NaN/Inf` (`IR-07`). Khi chưa truyền, mục `GROUP_C_PIPELINE_OUTPUT_VALIDATION` mang trạng thái `SKIP`.
5. **Dữ liệu raw HCRL đầy đủ (`17.558.347` dòng thô = `17.558.346` hợp lệ + `1` dòng lỗi `988.872` ở `normal_run_data.txt`):** Hiện **chưa có** trong `./data/` nên phép kiểm tra full-data được đánh dấu **`SKIP`** (không bao giờ coi `SKIP` là `PASS`). Lưu ý chính sách `DEC-002` `exclude` mặc định ở B2/B3 loại `4 × 891.068 = 3.564.272` dòng (còn `13.994.074` dòng), kèm phương án `deduplicate` (giữ `1 × 891.068`) và `isolate`.

---

## 4. Cách chạy Pipeline, Sanity Check & Bộ Test

Từ thư mục `A2_IDS_INPUT_SPEC/`:

```bash
# 1. Kiểm tra cú pháp toàn bộ source & test
python -m compileall -q src tests examples

# 2. Chạy Sanity Check & sinh artifacts v1.1 + log mới
python examples/sanity_check_input_tensor.py

# Hoặc chạy trực tiếp dưới dạng Python module (chỉ in kết quả ra terminal)
python -m src.a2_input_spec.sanity_check

# 3. Kiểm định lại từng tệp .npz + .meta.json v1.1 đã lưu (SHA-256, schema, feature_order, shapes)
python examples/sanity_check_input_tensor.py --verify-npz artifacts/sanity_check_v1.1/mock_0_1_0_multiclass_tensors.npz --profile mock_10
python examples/sanity_check_input_tensor.py --verify-npz artifacts/sanity_check_v1.1/schema_v1_synthetic_b2_baseline_b_22_tensors.npz --profile b2_baseline_b_22
python examples/sanity_check_input_tensor.py --verify-npz artifacts/sanity_check_v1.1/b1_fixture_12rows_hcrl_frame_18_tensors.npz --profile hcrl_frame_18

# 4. Kiểm tra tái lập (chạy lặp 2 lần cùng seed & đối chiếu SHA-256/stats)
python examples/sanity_check_input_tensor.py --check-reproducibility

# 5. Chạy kiểm tra đầu ra khóa của Nhóm C (sau mốc 04/12 C -> A, B; hỗ trợ G1 CSV, G2 CSV, NPZ không meta, hoặc thư mục X.npy + y.npy)
python examples/sanity_check_input_tensor.py --c1-c2-output <path_to_file_or_c2_dir> --task-mode binary

# 6. Kiểm định một .npz ngoài (như từ C2) không kèm sidecar .meta.json
python examples/sanity_check_input_tensor.py --verify-npz <external_c2.npz> --profile b2_baseline_b_22 --task-mode binary --allow-no-meta

# 7. Chạy bộ test Sanity Check (Groups A-E: Valid, Invalid/Tamper, Boundary, 3D Sequence/INP-05, Repro/CLI)
python -m pytest tests/test_input_tensor_sanity_check.py -v -rs

# 8. Chạy toàn bộ test suite A2
python -m pytest -v -rs
```

---

## 5. Quy tắc đọc kết quả `PASS` / `FAIL` / `SKIP` & Exit Code

- **`PASS`**: Tiêu chí kiểm tra đạt yêu cầu thực tế (hoặc probe âm tính bắt được đúng ngoại lệ/cờ `FAIL` như thiết kế).
- **`FAIL`**: Phát hiện lỗi thực tế (ví dụ `NaN`, `±Inf`, tensor rỗng, sai shape/dtype, lệch `FEATURE_ORDER`, không nhất quán batch/sample, rò rỉ nhãn). Bất kỳ mục `FAIL` nào cũng làm `overall_status = "FAIL"` và **CLI trả về `exit code = 1`** (dùng được ngay trong CI/CD).
- **`SKIP`**: Kiểm tra không thể thực hiện vì thiếu đầu vào bên ngoài (như thiếu 5 file raw HCRL trong `data/`). **`SKIP` tách biệt hoàn toàn và không tính vào `PASS`.**

---

## 6. Cấu trúc Artifact & Log đầu ra

- **Artifacts & Logs `v1.1.1-sanity` đã thực thi thực tế (`03/12/2026`; kèm `array_sha256`, `array_keys`, `num_classes`, `66` chuỗi 3D sạch):**
  - Thư mục artifact `./artifacts/sanity_check_v1.1/`:
    - `mock_0_1_0_multiclass_tensors.npz` + `.meta.json` (`data_origin="MOCK DATA"`, `schema_version="0.1.0-mock"`, `seed=42`)
    - `schema_v1_synthetic_b2_baseline_b_22_tensors.npz` + `.meta.json` (`data_origin="SYNTHETIC_B1_B2"`, `schema_version="1.0.0"`, `b2_baseline_b_22`)
    - `b1_fixture_12rows_hcrl_frame_18_tensors.npz` + `.meta.json` (`data_origin="B1_FIXTURE_12_ROWS"`, `hcrl_frame_18`)
  - Bằng chứng chạy & kiểm thử tại `outputs/sanity_check/`:
    - [sanity_check_summary.json](../outputs/sanity_check/sanity_check_summary.json) (`89 PASS / 0 FAIL / 2 SKIP`)
    - [sanity_check_run.log](../outputs/sanity_check/sanity_check_run.log) (`1.1.1-sanity` CLI log)
    - [reproducibility_comparison.json](../outputs/sanity_check/reproducibility_comparison.json) (`reproducible: true`, `differences: []`)
    - [pytest_sanity_check.txt](../outputs/sanity_check/pytest_sanity_check.txt) (`19/19` ca kiểm thử Sanity Check Đạt)
    - [pytest_full_suite.txt](../outputs/sanity_check/pytest_full_suite.txt) (`79/79` ca kiểm thử đơn vị Đạt)

---

## 7. Giới hạn & Các kiểm tra cần chạy lại theo mốc 04/12 & dữ liệu thật

1. Hiện chưa có 5 file raw HCRL đầy đủ (`17.558.347` dòng thô = `17.558.346` hợp lệ + `1` lỗi `988.872`) và chưa tới mốc `04/12` khóa pipeline Nhóm C (`C1 c1_cleaner.py` → `C2 v0.3.0 / c2_week2.py`); hiện mới kiểm tra trên `MOCK DATA`, `SYNTHETIC_B1_B2` và `12` dòng `B1_FIXTURE_12_ROWS`.
2. **Mốc 04/12 (`GĐ1-03`, `INP-08`, `IR-07`):** Khi Nhóm C khóa đầu ra trên chuỗi HCRL liên tục đủ DLC `{2,5,6,8}`, chạy `python examples/sanity_check_input_tensor.py --c1-c2-output <file_or_c2_dir> [--profile <profile>]` và chạy `INP-05` (`verify_purge_gap_coverage`) trên từng tệp HCRL thật để đóng cảnh báo `72 NaN/Inf` từ C2 Tuần 2.
3. **Đồng bộ `IR-06` (`within_dlc_missing=reject`):** A2 (`src/a2_input_spec/adapter.py`) mặc định `reject`; tài liệu B2 (`feature_extraction_spec_v1.md` §6.2) vẫn còn mô tả cũ `NaN→0, mask=1`, cần xác nhận đồng bộ cuối với B2/C2 khi chốt pipeline.
4. **Hợp nhất repo (`GĐ1-04`, `IR-10`):** Chuẩn bị merge mã nguồn từ `A2_IDS_INPUT_SPEC` vào repo chung `SGOD-Group6-IDS` (C4).
5. Các quyết định `DEC-002..DEC-005`, `DEC-007..DEC-009` (`DEC-006 = N/A`), `D1..D7`, và ngưỡng định lượng `REQ-01` vẫn giữ trạng thái `OPEN / PENDING REVIEW`.
