# A2 REVIEWER HANDOVER — SGOD INPUT SPECIFICATION (`v1.1.1-sanity` / Report `v2.0`)

- **Dự án:** SGOD — Hệ thống Phát hiện Xâm nhập Học liên kết & Kiểm chứng Toàn vẹn Blockchain (`CAN Bus`)
- **Nhiệm vụ:** `A2` — Đặc tả Input Tensor, Thứ tự Đặc trưng (`FEATURE_ORDER`), Tiền xử lý Chống Rò rỉ Dữ liệu, Tích hợp Liên nhóm (`G1 -> G2`) & Phân tích Bài toán `Binary` / `Multiclass`
- **Phiên bản bàn giao:** Mã nguồn & Sanity Check `1.1.1-sanity` | Dual-Schema: `0.1.0-mock` (`MOCK`) + `1.0.0` (`PROPOSED`) | Báo cáo kỹ thuật: **`v2.0`**
- **Đối tượng nhận bàn giao:** Reviewer `A3` (Technical), `A1` (Architecture), Mentor

---

## 1. A2 thực hiện nhiệm vụ gì & Phạm vi theo `REQ-01`

Trong kiến trúc 3 tầng SGOD (`V2`), A2 định nghĩa và kiểm chứng **Hợp đồng Dữ liệu Đầu vào (`Input Data Contract`)** tại hai cổng giao diện:
- **Cổng `G1` (Nhóm B / C1 -> Loader C2):** Bảng thô đã chuẩn hóa (`16`, `17` hoặc `18` cột), giải mã `CAN ID` (`11/29-bit`, giữ số `0` đầu), giải mã `DATA_0..7` (`hex`/`decimal`/`auto`, phân biệt `0x00` trong DLC với padding ngoài DLC), kiểm tra `within_dlc_missing_policy="reject"` (`IR-06`).
- **Cổng `G2` (Loader C2 -> Mô hình IDS / FL Client):** Vector đặc trưng theo thứ tự khóa cứng `FEATURE_ORDER`, chia tập *split-first* chống rò rỉ (`purged_temporal_split`), tính 5 đặc trưng thời gian nhân quả có reset biên, `SimpleImputer(median)` + `Scaler` **chỉ fit trên `X_train`**, audit rò rỉ 7 chiều, và kiểm định tensor đầu vào/đầu ra (`float32` `(B, d)` / `(B_seq, L, d)`, nhãn `int64` `(B,)`).

**Đối chiếu `REQ-01` (`AC-01..AC-08`):**
- `AC-01 .. AC-07` (hợp đồng schema, thứ tự đặc trưng, kiểu tensor, chống rò rỉ, nhất quán train–inference, tái lập): **PASS** trong phạm vi dữ liệu đã chạy (`MOCK`, `SYNTHETIC_B1_B2`, `B1_FIXTURE_12_ROWS`).
- `AC-08` (định lượng hiệu năng mô hình/hệ thống thực tế — A4 đề xuất `FPR < 1%`, `Latency < 5 ms`): **`PARTIAL / OPEN`** vì thuộc giai đoạn huấn luyện & đo hệ thống FL+BC trên dữ liệu HCRL thật sau mốc `04/12`.

---

## 2. Những gì đã triển khai

1. **Dual-Schema & 4 Feature Profiles (`src/feature_config.py`):**
   - `mock_10` (`0.1.0-mock`, $d = 10$): giữ tương thích ngược 100% với `demo_pipeline` của A3 (`6` lớp mock kiểu CICIoV2024).
   - `hcrl_frame_18` (`1.0.0`, $d = 18$): baseline không phụ thuộc thời gian (`can_id_int`, `dlc`, `data_0..7`, `payload_mask_0..7`).
   - `b2_baseline_a_23` (`1.0.0`, $d = 23$): `hcrl_frame_18` + `5` đặc trưng thời gian nhân quả (`inter_arrival_time`, `global_iat`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`).
   - `b2_baseline_b_22` (`1.0.0`, $d = 22$): bỏ `can_id_int` để chống shortcut learning (`DEC-007` & `A4 DF-2` ablation `no_can_id`).
2. **Adapter giải mã & đặc trưng thời gian nhân quả (`src/adapter.py`):** Sửa lỗi `pd.to_numeric()` đọc sai hex (`"fe"`, `"ab"`, `"68"`) từng phát hiện ở script `B2`; hỗ trợ `11/29-bit CAN ID`, `encode_can_id_fixed_domain` (`type_separated`, `domain_29bit`, `domain_11bit_strict`), `encode_can_id_bit_vector`, nhận diện `16–18` cột (`C1`/`B1`/`B3`), ánh xạ `observed_flag`/`observed` & `inferred_from_source`/`inferred`.
3. **Schema & Leakage Audit (`src/schema.py`, `src/leakage_audit.py`):** Chặn cứng **12 cột rò rỉ/metadata** (`EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS`); giữ lặp ECU hợp lệ (`duplicate_strategy="keep"`); cô lập đoạn đuôi trùng `891.068` dòng (`shared_tail_policy`: `exclude`/`isolate`/`keep`); kiểm toán 7 chiều bảo toàn thứ tự thời gian và `scaler.n_samples_seen_ == len(X_train)`.
4. **Tiền xử lý Split-First & Chuỗi 3D nhân quả (`src/preprocessing.py`, `src/tensor_validation.py`, `src/label_mapping.py`):**
   - `purged_temporal_split` (`70% / 15% / 15%`, Purge Gap `1%`) đáp ứng `INP-05`.
   - `build_causal_3d_sequences()` chặn cửa sổ trượt vượt biên `split`/`source_file`/`segment_id`/`gap > 1.0s` (trên synthetic `3 × 25` khung Train `L=4`: chặn `6` cửa sổ rò biên, xuất sạch `66` chuỗi `(66, 4, 22)`).
   - `LabelMapper`: hỗ trợ cả Binary `{0,1}` và Multiclass (`5` lớp HCRL `{"normal":0,"dos":1,"fuzzy":2,"gear":3,"rpm":4}`, hoặc `6` lớp mock).
5. **Sanity Check & Vá kiểm soát `1.1.1-sanity` (`src/sanity_check.py`, `examples/sanity_check_input_tensor.py`):** Tích hợp đủ `M-01` (phân biệt CSV `G1` vs `mock_10`), `M-02` (chuẩn hóa `timestamp` CSV G1), `M-03` (bắt chuỗi `"na"/"nan"/"null"/"none"/""` trên CSV `G2` của `C2`), kiểm tra `--verify-npz` (`SHA-256`), `--check-reproducibility`, và `--c1-c2-output`.

---

## 3. Cách chạy kiểm thử & CLI xác minh

Chạy tại thư mục gốc `A2_IDS_INPUT_SPEC/` (yêu cầu Python `>= 3.10`, khuyến nghị `3.13.9` với các gói trong `requirements.txt`):

```bash
# 1. Kiểm tra biên dịch cú pháp
python -m compileall -q src tests examples

# 2. Chạy Sanity Check CLI (sinh artifacts/sanity_check_v1.1 & outputs/sanity_check/)
python examples/sanity_check_input_tensor.py

# 3. Kiểm tra SHA-256 & cấu trúc cả 3 gói .npz v1.1
python examples/sanity_check_input_tensor.py --verify-npz ./artifacts/sanity_check_v1.1/mock_0_1_0_multiclass_tensors.npz --profile mock_10
python examples/sanity_check_input_tensor.py --verify-npz ./artifacts/sanity_check_v1.1/schema_v1_synthetic_b2_baseline_b_22_tensors.npz --profile b2_baseline_b_22
python examples/sanity_check_input_tensor.py --verify-npz ./artifacts/sanity_check_v1.1/b1_fixture_12rows_hcrl_frame_18_tensors.npz --profile hcrl_frame_18

# 4. Kiểm tra tái lập độc lập
python examples/sanity_check_input_tensor.py --check-reproducibility

# 5. Chạy test Sanity Check & toàn bộ pytest
python -m pytest tests/test_input_tensor_sanity_check.py -v -rs
python -m pytest -v -rs

# 6. (Sau mốc 04/12 khi có đầu ra khóa C1 -> C2)
python examples/sanity_check_input_tensor.py --c1-c2-output <path_to_c1_c2_output> --profile b2_baseline_b_22 --task-mode binary
```

---

## 4. Kết quả xác minh thực tế & Tính xác thực bằng chứng

- **Phiên chạy thực tế gần nhất (`2026-12-01T17:55:51Z`, tức `02/12/2026 00:55–00:58 +07:00` qua `pack_a2_handover.ps1` trên `Python 3.13.9`, Windows 11, `pytest 8.4.2`, `numpy 2.3.5`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `joblib 1.5.2`):**
  - **Targeted Sanity Tests (`test_input_tensor_sanity_check.py`):** **`17/17 PASSED` (`36.95s`)** — xem `outputs/sanity_check/pytest_sanity_check.txt`.
  - **Full Pytest Suite (9 tệp test):** **`77/77 PASSED` (`41.25s`, 0 failed, 0 skipped)** — xem `outputs/sanity_check/pytest_full_suite.txt`.
  - **Sanity Check CLI:** **`89 PASS / 0 FAIL / 2 SKIP` (Total `91`, `overall_status="PASS"`, `exit_code=0`)** — xem `outputs/sanity_check/sanity_check_summary.json` và `outputs/sanity_check/sanity_check_run.log`.
  - **Verify `.npz` (`--verify-npz`):** **`3/3` gói v1.1 PASS** (`38`, `49`, `16` checks), khớp `array_sha256` với `.meta.json`.
  - **Reproducibility (`--check-reproducibility`):** **`reproducible: true`**, `counts_match: true`, `check_ids_and_statuses_match: true`, `tensor_summaries_and_sha256_match: true` trên cả `8` khóa tensor, `differences: []` — xem `outputs/sanity_check/reproducibility_comparison.json`.
- **Kiểm tra ở vòng Release Audit hiện tại (`02/12/2026 01:35–01:45 +07:00`):**
  - Môi trường shell sandbox khi đóng gói release **không truy cập được Python runtime** (`NOT RE-EXECUTED` trong phiên này), nhưng đã xác minh qua dấu thời gian & `git status` rằng **không có bất kỳ tệp `.py` nào trong `src/`, `tests/`, `examples/` bị sửa đổi sau lần chạy `1.1.1-sanity` lúc `02/12/2026 00:55–00:58`**, nên toàn bộ log/artifact vẫn khớp 100% với mã nguồn bàn giao.

---

## 5. Cấu trúc gói bàn giao

```text
SGOD_A2_SanityCheck_Handover_v1.1.1/
├── A2_RESEARCH_REPORT_FINAL.md / .docx / .pdf   # Báo cáo chính thức v2.0 (W1+W2 re-audit, 15 trang PDF)
├── A2_REVIEWER_HANDOVER.md                      # Tài liệu hướng dẫn nhanh cho Reviewer A3 (tệp này)
├── A2_HANDOVER_MANIFEST.md                      # Manifest phát hành, phạm vi & danh sách loại trừ
├── A2_FULL_REAUDIT_W1_W2.md                     # Biên bản đối chiếu bằng chứng W1 + W2
├── A2_W1_W2_TRACEABILITY.md                     # Ma trận truy xuất nguồn gốc W1/W2 -> A2
├── A2_REPORT_CHANGELOG.md                       # Nhật ký thay đổi v1.0/v1.2 -> v2.0
├── SHA256SUMS.txt                               # Bảng mã băm SHA-256 toàn bộ tệp trong gói
├── README.md                                    # Hướng dẫn chính của dự án A2
├── requirements.txt                             # Thư viện Python tối thiểu
├── src/                                         # 9 mô-đun cài đặt chính thức
├── tests/                                       # 9 tệp pytest + 5 tệp fixture chuẩn hóa B1 (12 dòng)
├── examples/                                    # CLI demo, integration v1.0.0 & sanity check
├── docs/                                        # Tài liệu đặc tả chi tiết, checklist, handover A2
├── artifacts/                                   # Gói .npz/.joblib + .meta.json (mock_10 & sanity_check_v1.1)
└── outputs/sanity_check/                        # Log/JSON thực chạy 1.1.1-sanity (89/0/2, 77/77, repro=true)
```

---

## 6. Bảng phân tách PASS vs SKIP vs OPEN / BLOCKED

| Nhóm trạng thái | Hạng mục cụ thể | Ghi chú bắt buộc |
|---|---|---|
| **PASS (trong phạm vi đã chạy)** | `compileall`, `77/77 pytest`, `17/17` Sanity Check, `89/91` CLI checks (`MOCK DATA`, `SYNTHETIC_B1_B2`, `B1_FIXTURE_12_ROWS`), `3/3` `.npz SHA-256`, `reproducible: true` | Chỉ đại diện cho `MOCK`, `SYNTHETIC` và `12` dòng `B1 fixture`; **không** thay thế thực nghiệm HCRL đầy đủ. |
| **SKIP (giữ nguyên trung thực)** | `GROUP_C_PIPELINE_OUTPUT_VALIDATION` (`1 SKIP`); `REAL_RAW_HCRL_FULL_VALIDATION` (`1 SKIP`) | Chờ Nhóm C khóa đầu ra `C1->C2` (mốc `04/12`) và đặt đủ 5 tệp HCRL thô (`17.558.347` dòng) vào `./data/`. |
| **OPEN / BLOCKED / PENDING_APPROVAL** | `REQ-01 AC-08` (`PARTIAL / OPEN`); `D-01` (HCRL vs CICIoV2024) & HCRL License (`OPEN / BLOCKED`); `D-02` (kiến trúc mô hình); `DEC-002` (shared tail 891.068: exclude vs isolate vs keep); `DEC-003` (Multiclass vs Binary); `DEC-004 & DEC-008` (partition client & `purged_temporal_split`); `DEC-005` (`17` vs `18` cột & giá trị `label_provenance`); `DEC-007` (chọn profile chính); `DEC-009` (window `1.0s` / `10` khung); `IR-06` (`reject` vs `0+mask=1`); chiến lược chuẩn hóa FL Non-IID (`Fixed Protocol Scaling` vs `StandardScaler` vs `Federated Mean/Var`) | Không tự ý chuyển thành `DONE`/`PASS`/`APPROVED` nếu chưa có quyết định Mentor/A1/A3 và bằng chứng thực nghiệm thật. |

---

## 7. Phụ thuộc liên nhóm & Những việc Reviewer A3 cần kiểm tra

**Phụ thuộc cần nhóm khác & Mentor xác nhận trước mốc `04/12`:**
- **B1 / B2 / C1 / C4:** Chốt dứt điểm số cột `17` vs `18` (`segment_id`, `DEC-005`), chính sách `shared_tail` (`DEC-002`), đồng bộ lỗi `pd.to_numeric()` đọc hex ở `B2`, cập nhật tài liệu `B2 §6.2` (`IR-06`).
- **C2:** Thay `.fillna(0.0)` toàn cục trên `72 NaN` và lệch `X.npy` vs `features_with_label.csv` bằng `SimpleImputer` train-only / split-first trước khi chạy `sanity_check_input_tensor.py --c1-c2-output`.
- **C4:** Nâng `Dockerfile` từ `python:3.9-slim` lên `>= 3.10` và sửa check chữ thường `dos_dataset.csv` trong `smoke_test.py` trước khi merge vào `SGOD-Group6-IDS`.
- **A1 / A3 / A4 / Mentor:** Chốt `D-01` & License, `DEC-003` (Multiclass chính + Binary baseline), `DEC-007` (profile chính `hcrl_frame_18` vs `b2_baseline_b_22`), và phương án chuẩn hóa FL Non-IID (`Fixed Protocol Scaling` vs `Federated Mean/Var`).

**Checklist dành cho Reviewer A3 khi kiểm tra gói bàn giao:**
1. Kiểm tra `SHA256SUMS.txt` và file `.zip.sha256` để xác nhận toàn vẹn lưu trữ gói bàn giao.
2. Chạy lại `python -m pytest -v -rs` và `python examples/sanity_check_input_tensor.py --check-reproducibility` trên môi trường Python local của Reviewer để tái xác minh độc lập (`77/77`, `89/0/2`, `reproducible=true`).
3. Đối chiếu `src/feature_config.py` với `experiment_config.json` của A3 (`0.1.0-mock`) và hợp đồng `Schema 1.0.0` (`18/22/23` chiều).
4. Review chiến lược **FL Non-IID Normalization** (Mục 7.4 báo cáo) và quyết định **Binary vs Multiclass** (Chương 8 báo cáo).
5. Kiểm tra cơ chế `purged_temporal_split` (`70/15/15`, `gap=1%`) và `build_causal_3d_sequences()` để đồng bộ module Temporal/Purge đang `NOT_IMPLEMENTED` bên A3.
6. Xác nhận danh sách **9 mâu thuẫn liên nhóm** (Chương 9 báo cáo) trước phiên hợp nhất `04/12`.
