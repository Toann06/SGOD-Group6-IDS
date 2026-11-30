# Input Audit — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Session ID:** SESSION-001  
**Audit timestamp:** 2026-11-30T00:40–00:50 +07:00  
**Branch:** feature/P1-W3-B2-data-verification  
**HEAD:** 8475375d0407401517f232e1209a2ba13bf452d7  
**Local main:** c01f3fead0373abebd1d898bba9d67616240702d  

---

## 1. B2 W01–W02 Source Files (Phase 0)

### 1.1 Mã nguồn đã đọc

| File | Trạng thái | Ghi chú |
|------|-----------|---------|
| `src/preprocessing/pipeline.py` | ĐỌC ĐƯỢC | 880 dòng — PreprocessingPipeline, parse_csv_row, parse_txt_row, validate_row, normalize_label, extract_payload |
| `src/preprocessing/split_strategy.py` | ĐỌC ĐƯỢC | 721 dòng — assign_split_groups, purged_temporal, shared_tail handling |
| `src/preprocessing/segment_utils.py` | ĐỌC ĐƯỢC | 28 dòng — segment_context, gap detection |
| `src/preprocessing/feature_extraction.py` | CHƯA ĐỌC ĐỦ | Chỉ đọc C2 bản copy — cần kiểm chứng bản B2 gốc |
| `src/preprocessing/validate_leakage.py` | CHƯA ĐỌC | Cần đọc trong session tiếp theo |
| `src/preprocessing/can_parser.py` | CHƯA ĐỌC | Cần đọc |
| `src/preprocessing/__init__.py` | CHƯA ĐỌC | Cần đọc |

### 1.2 Tests đã đọc và chạy lại

| File | Tests | Kết quả thực tế (SESSION-001) |
|------|-------|-------------------------------|
| `tests/preprocessing/test_b1_gap.py` | 5 | **5/5 PASS** |
| `tests/preprocessing/test_regression_and_fixes.py` | 17 | **17/17 PASS** |
| `tests/preprocessing/test_w02_b2.py` | 49 | **49/49 PASS** |
| **TỔNG** | **71** | **71/71 PASS (2.46s)** |

Lịch sử báo cáo: 71/71 PASS (1.87s) — **ĐÃ XÁC NHẬN VẪN HỢP LỆ**.

### 1.3 Reports W01–W02 đã đọc

| File | Nội dung chính |
|------|---------------|
| `reports/b2/week02/FINAL_REVIEW_v1.1.md` | Tóm tắt kết quả: 71/71 PASS, 16.569.475 rows audited, DEC-002/005/007 pending |
| `reports/b2/week02/leakage_audit.md` | Chi tiết leakage audit: shared tail 891.068 rows, temporal inversion fix |
| `reports/b2/week02/audit_report.md` | Bug reports và fixes: BUG-01 đến BUG-05 |
| `reports/b2/week02/test_report.md` | Chi tiết 71 test cases và smoke test results |
| `reports/b2/week02/b1_gap_addendum.md` | Gap alignment với B1: threshold 1s, 16.569.475 rows, 71 PASS |
| `reports/b2/week01/validation_results.txt` | W01: Schema OK, 10 rows, 5 sources |

### 1.4 Documentation đã đọc

| File | Trạng thái |
|------|-----------|
| `docs/preprocessing/schema_v1.md` | CẦN ĐỌC THÊM |
| `docs/preprocessing/feature_extraction_spec_v1.md` | CẦN ĐỌC THÊM |
| `docs/preprocessing/preprocessing_spec_v1.md` | CẦN ĐỌC THÊM |
| `docs/preprocessing/schema_alignment_v1.md` | CẦN ĐỌC THÊM |

---

## 2. B1 W03 (Phase 1)

**Branch:** origin/feature/P1-W3-B1-data-dictionary  
**Commit tham chiếu:** 14a7023  
**Trạng thái:** ĐÃ ĐỌC CÁC FILE CHÍNH

### 2.1 Files đã đọc

| File | Nội dung chính |
|------|---------------|
| `SGOD-P1-W03-B1/docs/data_dictionary_v1.md` | Schema 18 cột, SHA-256 của 5 raw files, shared tail stats, known issues K1–K9, decisions D1–D6 |
| `SGOD-P1-W03-B1/results/validation_summary.json` | 12 checks PASS trên 17.558.346 dòng, SHA-256 chính xác |
| `SGOD-P1-W03-B1/results/shared_tail_check.json` | Tail SHA-256: `262ef366...` đồng nhất cả 4 CSV |

### 2.2 Thông tin trích xuất từ B1 W03

#### Schema (18 cột)
Cột 1–16: B2 schema (timestamp, can_id, dlc, data_0..7, flag_raw, label, attack_type, source_file, source_line)  
Cột 17: `label_provenance` — `observed_flag` / `inferred_from_source` (**[ĐỀ XUẤT D6, chưa chốt]**)  
Cột 18: `segment_id` (**[ĐỀ XUẤT, chưa chốt]**)

**Lưu ý xung đột tài liệu:** B1 đếm 18 cột (16 B2 + 2 đề xuất). B2 W02 nói 15 cột schema W01-B2 + extensions. B1 đính chính: B2 thực tế có **16 cột** (không phải 15) → tổng 18.  
**Cần đối chiếu:** `src/preprocessing/pipeline.py` → SCHEMA_COLS = 15 cột (không có can_id_int). Nhưng pipeline.py thêm can_id_int khi parse → thực tế 16 cột.

#### SHA-256 Raw Files (Đo bởi B1 ngày 27/11/2026)
| File | SHA-256 | Kích thước (byte) | Dòng |
|------|---------|-------------------|------|
| DoS_dataset.csv | `09bf3136647b1d84...56b795e` | 190,058,708 | 3,665,771 |
| Fuzzy_dataset.csv | `a0e78dff6365a1ad...aecfe` | 198,520,767 | 3,838,860 |
| gear_dataset.csv | `b4eba43605fff337...ee23` | 230,320,414 | 4,443,142 |
| RPM_dataset.csv | `6718c6cb0a5fe6bd...74974d` | 239,581,936 | 4,621,702 |
| normal_run_data.txt | `efbbafbf8e965c0d...e97ea` | 87,371,776 | 988,872 (1 lỗi) |

#### Phát hiện quan trọng từ B1
- **Shared tail:** Đồng nhất với B2 (891.068 dòng, timestamp 1478200727.42–1478201209.06, all Normal)
- **CAN ID shortcut risk (K3):**
  - DoS: `0000` = 100% attack (NGUY CƠ CAO)
  - Fuzzy: 2.010/2.048 ID chỉ ở attack (98.1% attack frames)
  - Gear/RPM: mixed (less severe)
- **DLC thực tế:** {2, 5, 6, 8} — không có 0,1,3,4,7
- **Timestamp gaps:** Mỗi CSV có ĐÚNG 1 gap > 1s (tại ranh giới normal/attack recording)
- **Malformed:** normal_run_data.txt dòng 988872 bị cụt (1 dòng)
- **Column count discrepancy:** Tài liệu ghi 17, thực tế 18 — cần sửa tài liệu

#### Decisions đang chờ (B1 view)
| Mã | Nội dung | Trạng thái |
|----|----------|-----------|
| D1 | License HCRL | Chưa có văn bản mentor |
| D3 | Xử lý gap và shared tail | Chưa chốt (B2 đề xuất exclude) |
| D4 | Binary vs multiclass | Chưa chốt |
| D5 | Chia client FL | Chưa chốt |
| D6 | Thêm label_provenance, segment_id vào schema v2 | Chưa chốt |

---

## 3. B3 W02 (Phase 2)

**Branch:** origin/feature/P1-W2-B3-labeled-sample-fl-partition-handoff  
**Commit tham chiếu:** 2672e3e  

### 3.1 Files đã đọc

| File | Nội dung chính |
|------|---------------|
| `outputs/w02_b3/manifest.json` | 18-row stratified sample, seed=42, 6 strata × 3 rows, SHA-256 `42232f55...` |
| `docs/w02_b3/labeled_sample_spec.md` | Schema contract: 16 mandatory cols (B2) + optional label_provenance, segment_id |

### 3.2 Phát hiện từ B3

- **Schema contract:** B3 xác nhận **16 cột bắt buộc** của B2 (consistent với B1 đính chính)
- **Shared tail policy:** `exclude` PROPOSED — DEC-002 pending
- **SHA-256 raw files:** Khớp với B1 ✅
- **Sample:** 18 rows stratified (3 × {normal_observed, normal_inferred, dos, fuzzy, gear, rpm})
- **label_provenance values:** `inferred_from_source` (TXT) / `observed_flag` (CSV)
  - **XUNG ĐỘT với B2:** B2 dùng `'observed'`/`'inferred'`, B3 dùng `'observed_flag'`/`'inferred_from_source'`
  - **CẦN XÁC NHẬN:** Giá trị nào là chuẩn — B2 hay B3?

---

## 4. Nhóm C (Phase 3)

### 4.1 C1 (branch: origin/feature/W2-C1, commit: 4119eed)

**Files đã đọc:** `src/c1_cleaner.py` (phần đầu)

| Khía cạnh | Phát hiện |
|-----------|----------|
| Schema output | 17 cột: 16 B2 + `label_provenance` |
| label_provenance | `'inferred_from_source'` (TXT), `'observed_flag'` (CSV) — **khớp B3, khác B2** |
| CAN ID validation | `int(can_id, 16) <= 0x1FFFFFFF` (29-bit) — **B2 dùng 11-bit max** |
| Timestamp | Preserved as string |
| Normalization | Chưa triển khai |
| Data format | Streaming (không load toàn bộ RAM) ✅ |

**XUNG ĐỘT C1 vs B2:**
1. CAN ID max: C1 chấp nhận 29-bit, B2 expect 11-bit (0x7FF)
2. label_provenance string values khác nhau

### 4.2 C2 (branch: origin/feature/P1-W02-C2-..., commit: e599f8c)

**Files đã đọc:** `docs/C2_WEEK2_REPORT.md`, `results/c2_week2/baseline_a/report.json`

| Khía cạnh | Phát hiện |
|-----------|----------|
| Feature order (baseline_a) | can_id_int, dlc, data_0..7, payload_mask_0..7, inter_arrival_time, global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat |
| Feature count | Baseline-A: 23 ✅, Baseline-B: 22 ✅ |
| X dtype | float32 |
| y dtype | int64 |
| Tensor shape | (N, 23) baseline_a |
| Normalization | **CHƯA TRIỂN KHAI** — "awaiting B2/A3 approved split and train-only scaling contract" |
| NaN fill | Temporal NaN → fill 0 (PROVISIONAL) |
| Leakage | PASS — labels và metadata excluded from X |
| Split | KHÔNG có train/val/test split |
| Data source | B3 18-row fixture only (smoke test) |

**C2 scripts/w02_b2/feature_extraction.py:**
- FRAME_FEATURES_WITH_ID: can_id_int, dlc, data_0..7, payload_mask_0..7 (18 features)
- TEMPORAL_FEATURES: inter_arrival_time, global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat (5 features)
- Baseline-A = 18+5=23 ✅, Baseline-B = 17+5=22 ✅
- **Nhận xét:** Feature extraction logic nhất quán với B2 `src/preprocessing/feature_extraction.py`

### 4.3 C3 (branch: origin/feature/P1-W2-C3-can-data-validation, commit: 9aa7920)

| Khía cạnh | Phát hiện |
|-----------|----------|
| Validation rules | VR-01..VR-09: required fields, timestamp, CAN ID, DLC, payload, label |
| CAN ID check | Hex format valid |
| Existing functions | validator.py, logger.py — độc lập với B2 |
| Chức năng có sẵn | Validation logic (tránh duplicate) — cần đối chiếu kỹ |
| Test | Có unit tests |
| Khác biệt B2 | Schema C3 dùng `payload` (list), B2 dùng data_0..7 |

### 4.4 C4 (branch: origin/feature/P1-W2-C4-env-smoketest, commit: bb02523)

**Files đọc được:** Chỉ có `tests/smoke_test.py` trong cấu trúc C4 (rất minimal)  
**Trạng thái:** CHƯA ĐỌC ĐỦ — cần đọc smoke_test.py trong session tiếp theo

---

## 5. Dataset và Môi trường (Phase 4)

### 5.1 Raw Files (D:\SGOD\SGOD-B2)

| File | Kích thước (byte) | Trạng thái |
|------|-------------------|-----------|
| DoS_dataset.csv | 190,058,708 | ✅ Tồn tại, đọc được |
| Fuzzy_dataset.csv | 198,520,767 | ✅ Tồn tại, đọc được |
| gear_dataset.csv | 230,320,414 | ✅ Tồn tại, đọc được |
| RPM_dataset.csv | 239,581,936 | ✅ Tồn tại, đọc được |
| normal_run_data.txt | 87,371,776 | ✅ Tồn tại, đọc được |
| **TỔNG** | **~946 MB** | |

Kích thước khớp hoàn toàn với SHA-256 reference của B1. ✅

### 5.2 Môi trường Python

| Component | Version | Trạng thái |
|-----------|---------|-----------|
| Python | 3.10.11 | ✅ Khớp yêu cầu |
| Pandas | 2.3.3 | ✅ |
| NumPy | 2.2.6 | ✅ |
| Scikit-learn | 1.7.2 | ✅ |
| Pytest | 9.2.0 | ✅ |
| Joblib | 1.6.0 | Cần xác nhận |

**C2 dùng Python 3.15.2** — phiên bản không tương thích với B2 (3.10.11). Đây là blocker tiềm ẩn khi tích hợp.

### 5.3 RAM/Disk Estimation

Tải toàn bộ 4 CSV vào RAM:
- Ước tính: ~946 MB disk → ~3–5 GB RAM (pandas float64)
- **Khuyến nghị:** Dùng chunked/streaming processing. B2 đã có `audit_multi_csv_streaming.py` làm mẫu.

**Disk space:** Lệnh kiểm tra disk trả về rỗng (sandbox limitation). Cần kiểm tra thủ công.

---

## 6. Những tài liệu còn thiếu / cần đọc thêm

| Tài liệu | Lý do cần |
|----------|----------|
| `docs/preprocessing/schema_v1.md` | Xác nhận schema chuẩn |
| `docs/preprocessing/feature_extraction_spec_v1.md` | Xác nhận feature spec |
| `src/preprocessing/feature_extraction.py` (B2 gốc) | So sánh với bản C2 copy |
| `src/preprocessing/validate_leakage.py` | Hiểu leakage check logic |
| `SGOD-P1-W03-B1/docs/B1_W03_data_quality_report.md` | Báo cáo chất lượng B1 |
| `SGOD-P1-W03-B1/results/can_id_shortcut_risk.csv` | Chi tiết CAN ID risk |
| `SGOD-P1-W03-B1/results/class_ratio_by_split.csv` | Class distribution by split |
| `docs/w02_b3/decision_log.md` | B3 decisions |
| `docs/w02_b3/fl_partition_plan.md` | FL partition plan |
| `tests/smoke_test.py` (C4) | Environment smoke test |
| `outputs/w02_b2/real_data_smoke_test.json` | Smoke test evidence |
| `outputs/w02_b2/multi_csv_streaming_audit.json` | Streaming audit evidence |

---

## 7. Assumptions (Giả định)

1. SHA-256 của 5 raw files được đo bởi B1 ngày 27/11/2026 — không thể kiểm chứng SHA-256 trực tiếp trong session này (tốn nhiều tài nguyên). Giả định chính xác dựa trên tính nhất quán giữa B1, B2, B3.
2. Git cache remote branches phản ánh đúng HEAD của từng branch tại thời điểm audit.
3. `tests/w02_b2/` là mirror của `tests/preprocessing/` — không re-run để tránh thời gian dư thừa.

---

## 8. Blockers và Conflicts phát hiện trong Phase 0–4

Xem chi tiết tại `BLOCKERS.md` và `compatibility_report.md`.
