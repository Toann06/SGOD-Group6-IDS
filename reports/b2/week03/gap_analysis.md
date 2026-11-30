# Gap Analysis — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Session ID:** SESSION-001  
**Timestamp:** 2026-11-30T00:50 +07:00  
**Branch:** feature/P1-W3-B2-data-verification  

> [!IMPORTANT]
> Chỉ đánh dấu VERIFIED khi có bằng chứng thực tế. PARTIALLY VERIFIED khi có bằng chứng một phần. NOT VERIFIED khi chưa có bằng chứng. BLOCKED khi không thể kiểm chứng do blocker. NOT APPLICABLE khi không thuộc phạm vi.

---

## A. Data Leakage

| ID | Tiêu chí | Trạng thái | Bằng chứng hiện có | Khoảng trống W03 |
|----|----------|-----------|-------------------|-----------------|
| A1 | Exact observation overlap (source_file, source_line) giữa splits | PARTIALLY VERIFIED | T15, T16, R01, R03 tests PASS trên synthetic fixtures; smoke test 50k rows PASS | Chưa kiểm trên full 16.5M rows — cần formal verification script với streaming |
| A2 | Cross-file duplicate observations (ngoài shared tail) | PARTIALLY VERIFIED | Multi-CSV streaming audit: `cross_file_observation_overlap=False` trên 50k/file | Bằng chứng chỉ trên mẫu 50k/file, không phải toàn bộ |
| A3 | Shared-tail isolation (891.068 rows × 4 files) | PARTIALLY VERIFIED | `verify_shared_tail_full.py` xác nhận 891.068 rows/file; R01 tests PASS; B1 xác nhận độc lập | DEC-002 chưa được phê duyệt; bằng chứng full audit có nhưng không trong session này |
| A4 | Temporal boundary (train max < val min < test min) | PARTIALLY VERIFIED | R02 tests PASS; diagnose_split.py output trong leakage_audit.md | Chưa chạy lại trên full dataset session này |
| A5 | Purge gap (1% time range) giữa splits | PARTIALLY VERIFIED | 141 rows gap confirmed; R04 tests PASS | Cần verify gap rows không bị feature window look-ahead |
| A6 | Window overlap (rolling window không cross split boundary) | PARTIALLY VERIFIED | R04, T20 tests PASS; segment_context resets IAT at boundary | Chưa kiểm trên full data streaming |
| A7 | Preprocessing leakage (scaler fit train-only) | PARTIALLY VERIFIED | T17 test PASS; check_scaler_fitted_on_train_only() implemented | Chưa fit scaler trên real data và verify statistics |
| A8 | CAN ID shortcut risk | PARTIALLY VERIFIED | B1 đo: DoS `0000`=100% attack; Fuzzy 2048 IDs mostly attack; B2 có Baseline-B ablation | Chưa có formal risk quantification và ablation recommendation |
| A9 | FL partition leakage | NOT VERIFIED | FL partition plan chưa được phê duyệt (D5 pending) | Phụ thuộc vào quyết định của C/mentor |

**Phân biệt duplicate payload vs duplicate observation:**
- Duplicate payload (CAN periodic broadcast): BÌNH THƯỜNG — cùng ECU state → cùng bytes. Không phải leakage.
- Duplicate observation (source_file, source_line trùng): LEAKAGE thực sự.
- Pipeline B2 đã phân biệt rõ: hash dùng để detect, nhưng leakage check chính dựa trên (source_file, source_line).

---

## B. Split Reproducibility

| ID | Tiêu chí | Trạng thái | Bằng chứng hiện có | Khoảng trống W03 |
|----|----------|-----------|-------------------|-----------------|
| B1 | Deterministic ordering (sort by timestamp, stable) | PARTIALLY VERIFIED | `sort_values("timestamp", kind="stable")` trong code; T21 test PASS | Chưa verify trên full data với repeat run |
| B2 | Split membership stability (same rows in same splits) | PARTIALLY VERIFIED | T21 `test_same_seed_produces_identical_split` PASS | Chưa có cross-run comparison trên full data |
| B3 | Seed và configuration documented | VERIFIED | SEED=42, TRAIN_FRAC=0.70, VAL_FRAC=0.15, TEST_FRAC=0.15, GAP_FRAC=0.01 rõ ràng trong constants | ✅ |
| B4 | Stable observation identity (source_file, source_line) | VERIFIED | Mỗi row có (source_file, source_line) unique; parsed và preserved | ✅ |
| B5 | Split hashes (hash of split membership) | NOT VERIFIED | Không có split manifest/hash file được tạo ra | W03: cần tạo split manifest với SHA-256 của split membership |
| B6 | Repeat-run comparison (bit-exact reproduce) | NOT VERIFIED | Chưa có bằng chứng repeat run trên full data và so sánh | W03: cần implement và run reproducibility test |

---

## C. Dataset Versioning

| ID | Tiêu chí | Trạng thái | Bằng chứng hiện có | Khoảng trống W03 |
|----|----------|-----------|-------------------|-----------------|
| C1 | Raw file SHA-256 | PARTIALLY VERIFIED | B1 đo và ghi nhận trong validation_summary.json; B3 manifest khớp | Chưa đo lại SHA-256 từ local D:\SGOD\SGOD-B2 trong session này |
| C2 | Dataset manifest | PARTIALLY VERIFIED | B3 có `outputs/w02_b3/manifest.json`; không có manifest riêng của B2 cho raw files | W03: cần tạo manifest chính thức cho B2 |
| C3 | Schema version | PARTIALLY VERIFIED | Schema v1 documented trong docs/preprocessing/; chưa đọc đầy đủ session này | Cần đọc schema_v1.md và xác nhận version |
| C4 | Feature version và feature order | VERIFIED | Baseline-A/B với 23/22 features, thứ tự rõ ràng trong feature_extraction.py | ✅ |
| C5 | Preprocessing config version | PARTIALLY VERIFIED | PreprocessingPipeline.VERSION = "1.0.0"; config params trong fit_metadata | Chưa có formal config file được versioned |
| C6 | Split version/hash | NOT VERIFIED | Không có split version artifact | W03: cần implement split version artifact |
| C7 | Scaler artifact version | NOT VERIFIED | Pipeline có save()/load() nhưng chưa fit trên real data | W03: cần fit scaler trên real train data và save artifact |
| C8 | Code commit provenance | VERIFIED | Git branch feature/P1-W3-B2-data-verification, HEAD 8475375d... | ✅ |

---

## D. Normalization

| ID | Tiêu chí | Trạng thái | Bằng chứng hiện có | Khoảng trống W03 |
|----|----------|-----------|-------------------|-----------------|
| D1 | Fit only on training data | PARTIALLY VERIFIED | `PreprocessingPipeline.fit(train_df)` checks all rows must be 'train'; T17 test PASS | Chưa fit trên real train data |
| D2 | Validation/test transform only (no refit) | PARTIALLY VERIFIED | Code chỉ có `transform()` cho val/test; T17 test PASS | Chưa run on real data |
| D3 | Feature-wise verification (mean, std per feature) | NOT VERIFIED | Chỉ có IAT scaler; fit_metadata records iat_mean, iat_std | W03: cần verify statistics, kiểm chứng feature-wise |
| D4 | NaN và Inf handling | PARTIALLY VERIFIED | segment boundary → NaN IAT; `iat_scaled` returns None for NaN; C2 provisional fill=0 | Cần formal decision: fill NaN temporal features với 0 hay drop hay mask? |
| D5 | Constant features (zero variance) | PARTIALLY VERIFIED | `if self._iat_std == 0.0: self._iat_std = 1.0` guard exists | Chưa check other features cho constant variance |
| D6 | Scaler persistence (save/load) | PARTIALLY VERIFIED | `pipeline.save()`/`pipeline.load()` implemented với pickle | Chưa test persistence với real scaler parameters |
| D7 | Reproducibility (same scaler params on same data) | NOT VERIFIED | No test exists | W03: cần implement và test |
| D8 | Compatibility với C1/C2 | NOT VERIFIED | C2 explicitly states scaler NOT implemented — awaiting B2 contract | W03: B2 cần deliver normalization spec/artifact cho C2 |

**Phạm vi scaler hiện tại:**
- B2 W02: chỉ có IAT StandardScaler (mean/std trên inter_arrival_time)
- Các features khác (can_id_int, dlc, data_0..7, payload_mask_0..7): CHƯA NORMALIZED

**Câu hỏi chờ mentor:**
1. Normalize can_id_int hay giữ nguyên?
2. Normalize data_0..7 (payload bytes 0–255) hay giữ raw integer?
3. Normalize dlc (categorical 2/5/6/8) hay one-hot encode?
4. Normalize payload_mask (binary 0/1) — không cần normalize?
5. NaN fill strategy cho temporal features tại segment boundary?

---

## E. Tổng hợp Gap Analysis

### E.1 Items VERIFIED (có bằng chứng đầy đủ)
- Seed và config (B3)
- Stable observation identity (B4)
- Feature version và order (C4)
- Code commit provenance (C8)

### E.2 Items PARTIALLY VERIFIED (cần bổ sung W03)
- Exact observation overlap (A1) → cần formal streaming verification
- Cross-file duplicates (A2) → cần full-data verification
- Shared tail isolation (A3) → cần re-run audit và DEC-002 approval
- Temporal boundary (A4) → cần re-run trên full data
- Purge gap (A5) → cần verify no lookahead
- Window overlap (A6) → cần full-data streaming test
- Preprocessing leakage/scaler (A7) → cần fit on real data
- CAN ID shortcut risk (A8) → cần formal ablation
- Deterministic ordering (B1) → cần repeat-run on full data
- Split membership (B2) → cần cross-run comparison
- Raw SHA-256 (C1) → cần đo lại locally
- Dataset manifest (C2) → cần tạo B2 manifest
- Schema version (C3) → cần đọc docs
- Preprocessing config (C5) → cần formal config file
- Scaler fit train-only (D1/D2) → cần fit on real data
- NaN handling (D4) → cần formal decision
- Constant features (D5) → cần check all features
- Scaler persistence (D6) → cần test với real params

### E.3 Items NOT VERIFIED (cần triển khai trong W03)
- FL partition leakage (A9)
- Split hashes/manifest (B5)
- Repeat-run comparison (B6)
- Split version artifact (C6)
- Scaler artifact fitted on real data (C7)
- Feature-wise scaler statistics (D3)
- Reproducibility test (D7)
- Normalization compatibility với C1/C2 (D8)

### E.4 Items BLOCKED
- FL partition (D5): chờ mentor/C decision
- Full normalization spec: chờ DEC-002, DEC-005, DEC-007 approval
- label_provenance values: chờ reviewer/mentor để giải quyết conflict

---

## F. Ưu tiên W03 Implementation

| Priority | Item | Rationale |
|----------|------|-----------|
| P0 | label_provenance string conflict (B2 vs B1/B3/C1) | Không thể integrate nếu chưa giải quyết |
| P0 | NaN fill strategy decision | C2 đang dùng provisional fill=0 |
| P1 | Raw file SHA-256 verification locally | Cần để pin dataset version |
| P1 | Dataset manifest (B2 format) | Versioning artifact |
| P1 | Split hash/manifest artifact | Reproducibility proof |
| P1 | Fit scaler on real train data | Core W03 deliverable |
| P1 | Scaler artifact save và verify | Core W03 deliverable |
| P2 | Feature-wise normalization verification | QA for normalization |
| P2 | Repeat-run reproducibility test | Reproducibility proof |
| P2 | Formal leakage verification on streaming full data | Complete evidence |
| P3 | CAN ID ablation recommendation | For model team |
| P3 | FL partition leakage (if DEC resolved) | Depends on other decisions |
