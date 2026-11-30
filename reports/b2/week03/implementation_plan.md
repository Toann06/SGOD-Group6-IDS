# Implementation Plan — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Session ID:** SESSION-001  
**Status:** DRAFT — Chờ người dùng phê duyệt trước khi triển khai  
**Timestamp:** 2026-11-30T00:50 +07:00  

> [!IMPORTANT]
> Đây là kế hoạch khảo sát. KHÔNG được tự động triển khai. Chờ phê duyệt từ người dùng sau khi hoàn thành audit report.

> [!CAUTION]
> Các feature F5 (Normalization) và F6 (IDS-ready data) phụ thuộc vào DEC-002, DEC-005, DEC-007, DEC-008, DEC-W03-01 chưa được phê duyệt. Chỉ có thể implement mock/skeleton cho đến khi các quyết định này được chốt.

---

## Phạm vi W03-B2 (REQ-02)

1. **Leakage verification** — Formal audit với bằng chứng kiểm thử
2. **Split reproducibility** — Deterministic split với manifest
3. **Dataset versioning** — SHA-256, manifest, artifacts
4. **Normalization verification** — Scaler fit/transform trên real data

---

## Feature List

### F1: Leakage Verification (STREAMING)

**Mô tả:** Script kiểm tra leakage trên toàn bộ dataset bằng chunked/streaming approach  
**Acceptance criteria:**
- Chạy được trên 16.5M rows mà không vượt 8GB RAM
- Output JSON với các checks: observation_overlap, temporal_order, shared_tail, window_boundary
- Mỗi check có status: PASS/FAIL/NOT_VERIFIED
- Log file chi tiết

**Test strategy:**
- Unit tests trên synthetic fixtures (đã có 71 tests)
- Integration test với 50k/file sample
- Full-data run sau khi approve

**Ước tính chi phí:**
- RAM: ~2GB peak (chunked)
- Disk: ~10MB output
- Runtime: 5–15 phút (streaming 4 CSV)

**Dependencies:** DEC-002 approval cho shared_tail policy  
**Blockers:** DEC-002 pending

---

### F2: Split Reproducibility (MANIFEST)

**Mô tả:** Tạo split manifest artifact có thể reproduce split deterministically  
**Acceptance criteria:**
- Split manifest JSON với SHA-256 của split membership
- Repeat-run produces bit-identical split
- Document: seed, fracs, gap_frac, shared_tail_policy, timestamp_range per file
- Test: load manifest → regenerate split → compare → PASS

**Test strategy:**
- T21 đã verify deterministic split (fixture)
- W03: test on real sample (50k rows) with repeat run

**Ước tính chi phí:**
- RAM: ~500MB (50k sample)
- Disk: ~1MB manifest
- Runtime: <1 phút

**Dependencies:** None critical  
**Blockers:** None

---

### F3: Dataset Versioning (MANIFEST)

**Mô tả:** Tạo dataset manifest với SHA-256 raw files, feature version, schema version  
**Acceptance criteria:**
- `manifest.json` với SHA-256 của 5 raw files (đo tại D:\SGOD\SGOD-B2)
- Schema version, feature version
- Preprocessing config hash
- Code commit hash

**Test strategy:**
- Verify SHA-256 khớp với B1 reference values
- Test manifest load/validate script

**Ước tính chi phí:**
- RAM: minimal (stream SHA-256)
- Disk: ~1KB manifest
- Runtime: ~5 phút (hash 946MB files)

**Dependencies:** None  
**Blockers:** None — có thể run ngay khi approved

---

### F4: Normalization Verification (FRAMEWORK)

**Mô tả:** Fit scaler trên real train data, verify statistics, save artifact  
**Acceptance criteria:**
- Fit StandardScaler trên IAT của train split
- Save scaler artifact với metadata (version, fit_rows, mean, std)
- Load và verify: transform val/test không refit
- NaN handling documented và tested
- Feature-wise statistics recorded

**Test strategy:**
- T17 đã verify train-only fit (fixture)
- W03: add test on real 50k sample
- W03: add test cho NaN fill strategy

**Ước tính chi phí:**
- RAM: ~500MB (50k sample cho fit)
- Disk: ~100KB scaler artifact
- Runtime: <2 phút

**Dependencies:** DEC-008 (NaN fill strategy), DEC-W03-04 (normalize which features)  
**Blockers:** DEC-008, DEC-W03-04 pending

---

### F5: IDS-Ready Data Export (CONDITIONAL)

**Mô tả:** Export tensor arrays (X float32, y int64) cho IDS training  
**Acceptance criteria:**
- X shape (N, 23) baseline_a hoặc (N, 22) baseline_b
- y shape (N,) int64
- Finite values only (no NaN/Inf)
- Leakage check PASS
- Manifest với SHA-256

**Dependencies:** F1, F2, F3, F4 hoàn thành; DEC-002, DEC-007, DEC-008 approved  
**Blockers:** Nhiều decisions pending — CONDITIONAL

---

### F6: Documentation và Delivery

**Mô tả:** README cho W03, cập nhật reports  
**Acceptance criteria:**
- README_W03_B2.md với reproduce instructions
- Updated reports
- All artifacts versioned

---

## Implementation Schedule

```
Session hiện tại (SESSION-001):
  ✅ Phase 0–4: Audit hoàn thành
  ✅ Phase 5: Gap analysis
  ✅ Phase 6: Reports (đang tạo)
  → DỪNG. Chờ phê duyệt.

Session tiếp theo (sau phê duyệt):
  Phase 9 (F3): Dataset versioning — SHA-256, manifest (không cần approval)
  Phase 10 (F2): Split reproducibility — manifest, repeat-run test
  Phase 9 (F1): Leakage verification streaming (cần DEC-002 approval)
  Phase 12 (F4): Normalization — fit scaler (cần DEC-008 approval)
  Phase 14 (F5): IDS-ready export (cần tất cả approvals)
  Phase 15 (F6): Documentation
```

---

## Test Strategy

### Tests hiện có (71 unit tests) — ĐANG PASS ✅
- Schema validation, label mapping, payload extraction
- Shared tail isolation, chronological ordering
- Leakage detection (identity, hash, window)
- Scaler train-only fit
- Deterministic split

### Tests cần thêm trong W03

| Test ID | Mô tả | Phase |
|---------|-------|-------|
| W03-T01 | SHA-256 raw files khớp manifest | F3 |
| W03-T02 | Manifest load/validate round-trip | F3 |
| W03-T03 | Split repeat-run produces identical result on 50k sample | F2 |
| W03-T04 | Split manifest contains correct membership hashes | F2 |
| W03-T05 | Scaler fit on real 50k train data, stats recorded | F4 |
| W03-T06 | NaN fill strategy applied consistently | F4 |
| W03-T07 | Scaler save/load produces identical transforms | F4 |
| W03-T08 | Streaming leakage on 50k/file: PASS | F1 |
| W03-T09 | Feature-wise statistics recorded correctly | F4 |
| W03-T10 | X tensor finite, correct shape, label excluded | F5 |

---

## Risk Register

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|-----------|
| label_provenance conflict blocks integration | HIGH | HIGH | Escalate to reviewer immediately |
| Full-data run OOM | MEDIUM | MEDIUM | Use chunked streaming (already implemented) |
| DEC-002 not approved before deadline | MEDIUM | HIGH | Implement mock with both policies; document |
| NaN fill decision delays normalization | HIGH | MEDIUM | Implement provisional fill=0 with flag for review |
| C2 Python 3.15.2 incompatibility | LOW | MEDIUM | Verify C2 version; test against 3.10.11 |
