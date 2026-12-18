# A2 REPORT ADDENDUM — `v2.1` (Week 3 Integration & Technical Review Alignment)

- **Phiên bản báo cáo nền:** `v2.0` ([A2_RESEARCH_REPORT_FINAL.md](A2_RESEARCH_REPORT_FINAL.md), [.docx](A2_RESEARCH_REPORT_FINAL.docx), [.pdf](A2_RESEARCH_REPORT_FINAL.pdf) — `15` trang, giữ nguyên nội dung gốc ngày `02/12/2026`)
- **Phụ lục bổ sung (`v2.1`):** `04/12/2026` — Đồng bộ tích hợp vào repository nhóm `Toann06/SGOD-Group6-IDS` (nhánh `feature/P1-W3-A2-ids-input-spec`) theo 4 điểm góp ý kỹ thuật của A1 trước review A3.
- **Tác giả nhánh:** `trucngan1612` (`nguyenthitrngan@gmail.com`)

---

## 1. Tóm tắt 4 điều chỉnh tích hợp đã hoàn tất trên `SGOD-Group6-IDS`

| Hạng mục (Theo góp ý A1) | Vấn đề trên nhánh upload đầu (`1fa160d`) | Cách xử lý đã áp dụng | Trạng thái |
|---|---|---|---|
| **1. Xung đột `src/preprocessing.py` và `src/__init__.py`** | `main` đã có package `src/preprocessing/` của B2; tệp `src/preprocessing.py` + `src/__init__.py` của A2 gây che khuất module (`ImportError`) cho cả A2, B2, C1, C3. | Khôi phục `src/__init__.py` rỗng theo `origin/main`; gom toàn bộ 11 mô-đun A2 vào gói con `src/a2_input_spec/`; cập nhật import trong `src/a2_input_spec/*.py`, `examples/*.py`, `tests/test_*.py`, `docs/A2_*.md`; chỉnh `parents[1]` → `parents[2]` ở `eda.py`/`sanity_check.py`; tái tạo `artifacts/mock_*_pipeline.joblib` theo `src.a2_input_spec.preprocessing`. | **RESOLVED** |
| **2. Vị trí thư mục `artifacts/`** | Thư mục `artifacts/` nằm nhầm trong `docs/artifacts/`, lệch với CLI `--verify-npz` và `sanity_check.py`. | Di chuyển toàn bộ `docs/artifacts/` ra đúng `./artifacts/` tại gốc repo và xác minh `MOCK_ARTIFACT_VERSION_COMPAT = PASS`. | **RESOLVED** |
| **3. Bộ báo cáo `v2.0` & phụ lục `v2.1` + handover** | Nhánh chỉ có 7 tệp `docs/A2_*.md`, chưa kèm báo cáo `A2_RESEARCH_REPORT_FINAL` và hồ sơ bàn giao. | Giữ nguyên bộ `v2.0` (`A2_RESEARCH_REPORT_FINAL.{md,docx,pdf}`) và đưa đầy đủ cùng `A2_REVIEWER_HANDOVER.md`, `A2_HANDOVER_MANIFEST.md`, `A2_FULL_REAUDIT_W1_W2.md`, `A2_W1_W2_TRACEABILITY.md`, `A2_REPORT_CHANGELOG.md`, phụ lục `v2.1` này và `SHA256SUMS.txt` vào `reports/a2/week03/`. | **RESOLVED** |
| **4. Kiểm tra chéo toàn repo** | Chưa chạy kiểm chứng đồng thời A2 + B1 + B2 + C1 + C3 trên cùng cây thư mục hợp nhất. | Chạy lại `compileall`, `demo_pipeline.py`, Sanity Check CLI + tái lập, full A2 pytest và toàn bộ test repo (`tests/` + `SGOD-P1-W03-B1/tests/`). | **VERIFIED** |

---

## 2. Mở rộng chức năng Sanity Check `1.1.1-sanity` sau mốc `v2.0`

1. **Hỗ trợ đầu ra dạng thư mục `X.npy + y.npy` cho `--c1-c2-output` (`src/a2_input_spec/sanity_check.py`, `examples/sanity_check_input_tensor.py`):**
   - Bổ sung `_verify_external_npy_dir` cho phép truyền trực tiếp thư mục đầu ra của C2/W3-C1 chứa `X.npy` + `y.npy` (tùy chọn kèm `report.json` / `meta.json` / `metadata.json`), tự nhận diện `FeatureProfile` theo metadata hoặc chiều cuối `X.shape[-1]` (`23/22/18/10`), kiểm tra cấu trúc 2D/3D, `dtype`, hữu hạn (`NaN`/`±Inf`), chống collapse, `num_classes` theo hợp đồng (không suy ngược `max(y)+1`), và tính SHA-256 cho cả `X.npy` lẫn `y.npy`.
   - Test hồi quy mới: `test_group_c_c2_directory_x_y_npy_support_and_cli`.
2. **Hỗ trợ cột nhãn `mapped_label` cho bảng `features_with_label.csv` của C1/C2:**
   - Nhận diện `mapped_label` làm fallback sau `attack_type` (multiclass) và `label`, kèm parse số nguyên nghiêm ngặt và phát hiện nhãn vượt biên (`999`).
   - Test hồi quy mới: `test_group_c_csv_mapped_label_validation_and_oob_detection`.

---

## 3. Bằng chứng kiểm thử sau tích hợp trên `SGOD-Group6-IDS` (`04/12/2026`)

Thực thi trực tiếp trên cây thư mục hợp nhất `SGOD-Group6-IDS` (nhánh `feature/P1-W3-A2-ids-input-spec`, Python `3.13.9`, `numpy 2.3.5`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `pytest 8.4.2`):

| Hạng mục kiểm chứng | Phạm vi / Lệnh | Kết quả thực tế | Bằng chứng log |
|---|---|---|---|
| **Syntax & Mock Artifacts** | `python -m compileall -q src tests examples` & `python examples/demo_pipeline.py` | **PASS** (sinh lại `mock_binary_pipeline.joblib` & `mock_multiclass_pipeline.joblib`) | `artifacts/mock_*_pipeline.*` |
| **Sanity Check CLI** | `python examples/sanity_check_input_tensor.py` (`--verify-npz`, `--check-reproducibility`) | **89 PASS / 0 FAIL / 2 SKIP** (`exit_code=0`, `reproducible: true`, `differences: []`) | `outputs/sanity_check/sanity_check_summary.json` |
| **A2 Sanity Check Tests** | `python -m pytest tests/test_input_tensor_sanity_check.py -v -rs` | **19/19 PASSED (45.24s)** | `outputs/sanity_check/pytest_sanity_check.txt` |
| **Full A2 Test Suite** | 9 tệp `tests/test_*.py` của A2 | **79/79 PASSED (39.94s)** | `outputs/sanity_check/pytest_full_suite.txt` |
| **Cross-Repo Full Suite (A2 + B1 + B2 + C1 + C3 + B3)** | `python -m pytest tests SGOD-P1-W03-B1/tests -v -rs` | **310 passed, 1 skipped (64.43s)** (`1 skipped` là `tests/test_w3_c1.py:192` yêu cầu biến môi trường `SGOD_HCRL_RAW` chứa dữ liệu HCRL thật) | `outputs/sanity_check/pytest_cross_repo_all.txt` |

> [!NOTE]
> - Kết quả `310 passed, 1 skipped` chứng minh `0` xung đột import giữa `src/a2_input_spec/` (A2), `src/preprocessing/` (B2), `src/c1_cleaner.py` & `src/w3_c1.py` (C1), `src/data_validation/` (C3), và `SGOD-P1-W03-B1/` (B1).
> - Hai mục `SKIP` ở Sanity Check CLI (`GROUP_C_PIPELINE_OUTPUT_VALIDATION` và `REAL_RAW_HCRL_FULL_VALIDATION`) cùng `1 skipped` ở `test_w3_c1.py` vẫn giữ nguyên trạng thái `SKIP` trung thực do bộ 5 tệp raw HCRL `17.558.347` dòng không có trong repo Git.
