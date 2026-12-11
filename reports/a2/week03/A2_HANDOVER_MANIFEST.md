# A2 HANDOVER MANIFEST — SGOD INPUT SPECIFICATION (`v1.1.1-sanity` / Report `v2.0`)

## 1. Thông tin Phát hành & Kiểm soát Phiên bản

| Thuộc tính | Giá trị chính thức |
|---|---|
| **Tên gói bàn giao** | `SGOD_A2_SanityCheck_Handover_v1.1.1.zip` *(thư mục giải nén: `SGOD_A2_SanityCheck_Handover_v1.1.1/`)* |
| **File checksum ZIP** | `SGOD_A2_SanityCheck_Handover_v1.1.1.zip.sha256` + danh sách chi tiết `SHA256SUMS.txt` bên trong gói |
| **Release / Sanity Version** | `1.1.1-sanity` (`src/sanity_check.py`: `SANITY_CHECK_VERSION = "1.1.1-sanity"`) |
| **Dual-Schema Version** | `0.1.0-mock` (`MOCK`) + `1.0.0` (`PROPOSED`, `src/feature_config.py`) |
| **Report Version** | `v2.0` (`A2_RESEARCH_REPORT_FINAL.{md,docx,pdf}` — 15 trang PDF, không Mục lục) |
| **Thời điểm đóng gói** | `2026-12-03 09:30 (+07:00)` *(Asia/Bangkok — thực chạy local trên Python `3.13.9` lúc `03/12/2026 09:27–09:29 +07:00` sau khi bổ sung `--c1-c2-output` nhận thư mục `X.npy + y.npy`; chuẩn hóa POSIX `/` ZIP entries & redacted release log copies; bản báo cáo `v2.0` giữ nguyên không rebuild)* |
| **Git Branch / Commit** | Branch: `main` \| Base HEAD: `2a46866` (`feat(A2): complete IDS input tensor, feature order, and Binary/Multiclass spec (v0.1.0-mock)`) \| Working tree chứa thay đổi `v1.0.0` + `v1.1.1-sanity` + `v2.0` chưa commit *(giữ nguyên, không tự commit/push)* |
| **Trạng thái nghiệm thu** | `READY WITH LIMITATIONS` *(Code, tests & docs A2 trong phạm vi `MOCK + SYNTHETIC + B1_FIXTURE_12_ROWS` đã hoàn tất & đóng gói sạch; thực nghiệm HCRL đầy đủ & đầu ra khóa Nhóm C mốc `04/12` còn `SKIP / BLOCKED`)* |

---

## 2. Danh sách Nội dung được Đóng gói trong ZIP

### A. Báo cáo Chính thức (`v2.0`)
- `A2_RESEARCH_REPORT_FINAL.md` (`70.247` bytes — SHA-256: `f073655ddd19aa71a9371fd96620f942667005c54808de72896fe725639f4050`)
- `A2_RESEARCH_REPORT_FINAL.docx` (`53.649` bytes — SHA-256: `852f98ea78ee52ba047ae79df468a670f66f146cd144ee2a381409c4e36b9148`)
- `A2_RESEARCH_REPORT_FINAL.pdf` (`616.128` bytes, `15` trang — SHA-256: `f102d3dc99fe928c06981b403b89111cd7c1956dca66deb16d94fad8aea4529c`)

### B. Hồ sơ Re-Audit, Truy xuất & Nhật ký Thay đổi (`W1 + W2`)
- `A2_FULL_REAUDIT_W1_W2.md` (`18.807` bytes — SHA-256: `2feb67852ed01576fc41908134c8eefb2d069b43965a068ae91c8e675677b175`)
- `A2_W1_W2_TRACEABILITY.md` (`12.825` bytes — SHA-256: `54f15bd2074020e02bbbd50ad3cf36224d1601983fb90376e6fe2fb1979a8ba6`)
- `A2_REPORT_CHANGELOG.md` (`7.373` bytes — SHA-256: `fbc724a835a607f980c81075c6c6f507eef74d6f26bacb9b3f5b85d289da5c6e`)

### C. Bàn giao Reviewer & Hướng dẫn Chính
- `A2_REVIEWER_HANDOVER.md` (`13.491` bytes — SHA-256: `c6c68ff48a307907b0bbdb8dad9421f2d45fa8b25c5b669625a5112fea123e70`)
- `A2_HANDOVER_MANIFEST.md` *(tệp này — chi tiết phát hành & checksum nội bộ xem trong `SHA256SUMS.txt`)*
- `README.md` (`12.781` bytes — SHA-256: `e66ea9f4d5c584da182fd8c2abd2e66e932e7fbde8afdb94a3893b8d2d06191b`)
- `requirements.txt` (`110` bytes — SHA-256: `cd0f8e599094e2bc4735233a99863c4dd19bf844ddff65058771134b79d79694`)
- `SHA256SUMS.txt` *(SHA-256 mọi tệp bên trong gói bàn giao)*

### D. Mã nguồn, Kiểm thử, CLI & Tài liệu Đặc tả
- `src/` — 9 mô-đun Python (`__init__.py`, `feature_config.py`, `adapter.py`, `schema.py`, `label_mapping.py`, `preprocessing.py`, `leakage_audit.py`, `tensor_validation.py`, `sanity_check.py`, `mock_data.py`, `eda.py`).
- `tests/` — 9 tệp `pytest` (`test_can_id_payload_contract.py`, `test_feature_order.py`, `test_label_mapping.py`, `test_leakage_audit_v1.py`, `test_preprocessing.py`, `test_schema.py`, `test_schema_v1_integration.py`, `test_tensor_validation.py`, `test_input_tensor_sanity_check.py`) cùng `tests/fixtures/` (5 tệp fixture chuẩn hóa 12 dòng B1).
- `examples/` — `demo_pipeline.py`, `run_integration_v1.py`, `sanity_check_input_tensor.py`.
- `docs/` — Đặc tả kỹ thuật (`A2_Data_Input_Specification.md`, `A2_Feature_Order.md`, `A2_Input_Tensor_Specification.md`, `A2_Binary_vs_Multiclass.md`, `A2_Technical_Decisions.md`, `A2_Schema_v1_0_0_Integration_Spec.md`, `A2_Tensor_Sanity_Check_README.md`, và hồ sơ đối chiếu v1.1/v1.2).

### E. Artifacts & Bằng chứng Thực chạy (`1.1.1-sanity`)
- `artifacts/README.md`, `artifacts/mock_binary_pipeline.*`, `artifacts/mock_multiclass_pipeline.*` (`0.1.0-mock`)
- `artifacts/sanity_check_v1.1/`:
  - `mock_0_1_0_multiclass_tensors.npz` + `.meta.json`
  - `schema_v1_synthetic_b2_baseline_b_22_tensors.npz` + `.meta.json` (`X_seq_3d=(66, 4, 22)`)
  - `b1_fixture_12rows_hcrl_frame_18_tensors.npz` + `.meta.json`
- `outputs/sanity_check/`:
  - `sanity_check_summary.json` (`89 PASS / 0 FAIL / 2 SKIP`, `overall_status="PASS"`, `exit_code=0`, `executed_at_utc="2026-12-03T02:27:02.587008+00:00"`)
  - `sanity_check_run.log`
  - `reproducibility_comparison.json` (`reproducible: true`, `differences: []`, 8 keys)
  - `pytest_sanity_check.txt` (`18 passed in 44.38s`)
  - `pytest_full_suite.txt` (`78 passed in 52.95s`)

---

## 3. Bằng chứng Kiểm thử & Ghi chú Môi trường Chạy

- **Phiên thực thi gốc mới nhất:** Chạy thực tế qua `pack_a2_handover.ps1` lúc `2026-12-03T02:27:02+00:00` (`03/12/2026 09:27–09:29 +07:00`) trên Python `3.13.9`, `pytest 8.4.2`, `numpy 2.3.5`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `joblib 1.5.2` (bao gồm bài test hồi quy mới `test_group_c_c2_directory_x_y_npy_support_and_cli`).
- **Ghi chú đồng bộ báo cáo `v2.0` (`02/12/2026`):** Bộ `A2_RESEARCH_REPORT_FINAL.{md,docx,pdf}` (`v2.0`, `15` trang) ghi nhận mốc kiểm thử `77/77` trước bổ sung tùy chọn `--c1-c2-output` nhận thư mục `X.npy + y.npy` ngày `03/12`; toàn bộ phần sửa nhẹ ngày `03/12` chỉ mở rộng đầu vào `--c1-c2-output` + thêm 1 test hồi quy (`77 -> 78`) và giữ nguyên nội dung báo cáo `v2.0`.
- *(Lưu ý kỹ thuật & bảo mật đường dẫn: Checksum `SHA-256` chỉ xác minh tính toàn vẹn tệp khi truyền nhận, không thay thế kiểm tra logic kỹ thuật. Hai tệp log gốc tại `A2_IDS_INPUT_SPEC/outputs/sanity_check/pytest_*.txt` trong workspace được giữ nguyên gốc 100%; bản đóng gói trong ZIP bàn giao mang dấu đầu dòng `REDACTED COPY — ORIGINAL EVIDENCE PRESERVED IN WORKSPACE` do đã ẩn đường dẫn `C:\Users\...` thành `<PYTHON_EXECUTABLE>` / `<WORKSPACE_ROOT>` mà giữ nguyên toàn bộ kết quả, số test và thời lượng.)*

---

## 4. Giới hạn Đã biết & Danh sách Hạng mục Còn Mở

1. **2 mục `SKIP` tại Sanity Check CLI:** `GROUP_C_PIPELINE_OUTPUT_VALIDATION` (chờ `--c1-c2-output` khóa mốc `04/12`) và `REAL_RAW_HCRL_FULL_VALIDATION` (chờ 5 tệp HCRL thô `17.558.347` dòng trong `./data/`).
2. **`REQ-01 AC-08`:** `PARTIAL / OPEN` (cần đo FPR/Latency trên mô hình FL+BC dữ liệu thật).
3. **Các quyết định mở (`OPEN / BLOCKED / PENDING_APPROVAL`):** `D-01` (HCRL vs CICIoV2024) + HCRL License, `D-02`, `DEC-002..009`, `IR-06`, chiến lược chuẩn hóa FL Non-IID (`Fixed Protocol Scaling` vs `StandardScaler` vs `Federated Mean/Var`).
4. **Vấn đề ngoài phạm vi A2 cần nhóm B/C xử lý trước `04/12`:** Lỗi `pd.to_numeric()` đọc hex ở `B2`, `72 NaN` + `.fillna(0)` lệch CSV ở `C2`, lệch cột `17` (`C1`) vs `18` (`B1/B3/C4`), `C4 Dockerfile` dùng `python:3.9-slim` trong khi codebase dùng cú pháp `>= 3.10`, case tên tệp `dos_dataset.csv` trong `C4 smoke_test.py`, và thiếu SHA-256 trong `C3 W2 validator.py`.

---

## 5. Các Tệp Cố tình KHÔNG Đưa vào Gói Handover ZIP (và Lý do)

| Tệp / Thư mục loại trừ khỏi ZIP | Lý do loại trừ |
|---|---|
| `A2_TENSOR_SANITY_CHECK_FINAL_AUDIT_REVISED.{docx,pdf}` | Snapshot audit ngày `01/12` trước khi chạy `pack_a2_handover.ps1` (còn ghi chờ chạy local); đã được thay thế hoàn toàn bởi `A2_RESEARCH_REPORT_FINAL.{md,docx,pdf}` (`v2.0`) và `A2_REVIEWER_HANDOVER.md`. |
| `A2_TENSOR_SANITY_CHECK_REPORT.{docx,pdf}` | Báo cáo cũ của bản `v1.0.0-sanity` (`30/11`); giữ tại workspace lịch sử, tránh nhầm lẫn bản chính thức cho Reviewer. |
| `docs/archive_report_backups/` | Chứa các bản sao lưu cũ (`v1.0_backup.md`, `v1.2_backup.{docx,pdf}`); giữ nguyên tại workspace để bảo toàn lịch sử. |
| `artifacts/sanity_check_v1.0/` | Artifact cũ bản `1.0.0-sanity` (từng có `(72, 4, 22)` trước khi vá ranh giới chuỗi thành `66`); không dùng cho `v1.1.1-sanity`. |
| `outputs/test_evidence/` & `outputs/eda/` | Log kiểm thử `v1.2` (`60/60`, `26/11`) và đồ thị EDA mock; gói bàn giao chỉ mang log `1.1.1-sanity` hiện hành trong `outputs/sanity_check/`. |
| `__pycache__/`, `.pytest_cache/`, `*.pyc`, `.git/`, `./data/`, `*.zip` | File cache biên dịch, metadata VCS, thư mục dữ liệu trống và gói lưu trữ lịch sử (`_PRE_RUN.zip`, `v1.2.zip`). |
