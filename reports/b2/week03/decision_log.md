# Decision Log — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Session ID:** SESSION-001  
**Timestamp:** 2026-11-30T00:50 +07:00  

> [!NOTE]
> Các quyết định được kế thừa từ W01-W02 và các thành viên khác. W03-B2 không tự ý chốt bất kỳ quyết định kỹ thuật nào đang chờ mentor/reviewer.

---

## Decisions Inherited from W01-W02-B2 (PENDING)

| DEC ID | Nội dung | Trạng thái | Responsible | Ghi chú |
|--------|---------|-----------|-------------|---------|
| DEC-002 | Shared tail policy: `exclude` (default) thay vì `train` (B1 đề xuất ban đầu) | **PENDING REVIEWER/MENTOR** | Mentor, B1 reviewer | B2 đã implement `exclude` như default; B3, B1 đều reference là proposed |
| DEC-003 | Schema v2 format: label_provenance values | **PENDING MENTOR** | Mentor, B1, B2 | B2 dùng `'observed'`/`'inferred'`; B1/B3/C1 dùng `'observed_flag'`/`'inferred_from_source'` — CONFLICT |
| DEC-004 | segment_id trong schema v2 | **PENDING MENTOR** | Mentor, B1, B2 | Hiện tại batch-local; production streaming cần global segment IDs |
| DEC-005 | Thêm `label_provenance` và `segment_id` vào Schema v2 | **PENDING REVIEWER APPROVAL** | B1 Reviewer | B2 W02 đã propose, B3 đã include as optional |
| DEC-007 | Baseline-A (23 features, with can_id_int) là mặc định | **PENDING REVIEWER APPROVAL** | B1 Reviewer | B2 W02 đã implement cả A và B; C2 đã smoke test cả hai |
| DEC-008 | NaN fill strategy cho temporal features tại segment boundary | **PENDING** | Mentor, B2, A3 | C2 provisional fill=0; B2 trả về None/NaN; không có quyết định chính thức |
| DEC-009 | Window size (IAT_WINDOW=10, FREQ_WINDOW_S=1.0) | **PENDING REVIEWER APPROVAL** | B1 Reviewer | C2 report reference DEC-007/009 |

---

## Decisions Inherited from B1 W03 (PENDING)

| DEC ID | Nội dung | Trạng thái | Responsible |
|--------|---------|-----------|-------------|
| D1 (B1) | License HCRL khi có công ty SGOD | PENDING | Mentor, bằng văn bản |
| D3 (B1) | Xử lý 4 gap và đoạn đuôi | PENDING (B2 proposed exclude) | Mentor, nhóm B |
| D4 (B1) | Binary hay multiclass | PENDING | Mentor, A |
| D5 (B1) | Chia client FL | PENDING | Mentor, C |
| D6 (B1) | Thêm label_provenance, segment_id | PENDING | B2 (cần mentor xác nhận) |

---

## New Decisions Identified in W03 Audit (PENDING)

| DEC ID | Nội dung | Trạng thái | Proposed by |
|--------|---------|-----------|-------------|
| DEC-W03-01 | label_provenance string conflict: B2 `'observed'`/`'inferred'` vs B1/B3/C1 `'observed_flag'`/`'inferred_from_source'` | **PENDING MENTOR** — B2 KHÔNG tự chốt | SESSION-001 audit |
| DEC-W03-02 | CAN ID max validation: B1 11-bit (0x7FF) vs C1 29-bit (0x1FFFFFFF) — quy tắc nào chuẩn? | PENDING | SESSION-001 audit |
| DEC-W03-03 | Python version requirement: B2 3.10.11 vs C2 3.15.2 — cần xác nhận C2 version và đồng thuận team | PENDING | SESSION-001 audit |
| DEC-W03-04 | Normalize payload bytes (data_0..7, 0–255 → ?)  và can_id_int và dlc hay không? Nếu normalize thì dùng StandardScaler hay MinMaxScaler? | PENDING MENTOR | SESSION-001 audit |
| DEC-W03-05 | Split manifest format: JSON hay CSV? Nội dung tối thiểu là gì? | PENDING B1 Reviewer | SESSION-001 audit |
| DEC-W03-06 | Full-data leakage verification: có bắt buộc chạy full 16.5M rows hay đủ với stratified sample + các test đã có? | PENDING MENTOR | SESSION-001 audit |

---

## Decisions Already Made (CONFIRMED)

| DEC ID | Nội dung | Trạng thái | Evidence |
|--------|---------|-----------|---------|
| SEED=42 | Random seed cho split | CONFIRMED | Constant trong split_strategy.py |
| TRAIN/VAL/TEST = 70/15/15 | Split ratios | CONFIRMED | Constants trong split_strategy.py |
| GAP_FRAC = 0.01 | Purge gap 1% | CONFIRMED | Constants trong split_strategy.py |
| Shared tail TS range | 1478200727.419470–1478201209.058944 | CONFIRMED | B1 V09, B2 audit, B3 manifest |
| Shared tail count | 891,068 rows × 4 files | CONFIRMED | Multiple evidence sources |
| Leakage identity | (source_file, source_line) based | CONFIRMED | 71 tests PASS |
| IAT scaler | StandardScaler (mean/std of train IAT) | CONFIRMED | PreprocessingPipeline.fit() |
| Baseline-A features | 23 (18 frame + 5 temporal) | CONFIRMED | B2 code, C2 smoke test |
| Baseline-B features | 22 (without can_id_int) | CONFIRMED | B2 code, C2 smoke test |

---

## Decision Summary for Reviewer

**Cần B1 Reviewer xác nhận ngay:**
1. DEC-W03-01: label_provenance string values — đây là breaking incompatibility
2. DEC-002: shared_tail_policy="exclude" approval
3. DEC-005: schema v2 approval (label_provenance, segment_id)
4. DEC-007: Baseline-A as default

**Cần Mentor xác nhận:**
1. DEC-W03-04: Normalization scope (which features to normalize)
2. DEC-008: NaN fill strategy
3. D4: Binary vs multiclass
4. D5: FL partition plan
5. DEC-W03-06: Full-data verification requirement
