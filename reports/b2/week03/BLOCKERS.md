# BLOCKERS — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Last updated:** 2026-12-01T00:30:30+07:00 (SESSION-009)  

---

## Closed / Resolved Blockers

| Old ID | Description | Resolution |
|--------|-------------|------------|
| BLK-006 (old) | Full-data SHA-256 not computed | ✅ RESOLVED — SESSION-003: sha256 computed for all 5 files, B1 match = True |
| BLK-007 (old) | C4 smoke test not read | ✅ RESOLVED — SESSION-003: C4 read, consistent with B2 schema |
| BLK-009 (old) | docs/preprocessing/*.md not fully read | ✅ RESOLVED — SESSION-002/003: all spec files read |
| BUG-001 | `check_L01` logic inverted | ✅ FIXED — SESSION-004 |
| BUG-002 | `check_L08` wrong API call | ✅ FIXED — SESSION-004 |
| BUG-003 | CLI CSV no header | ✅ FIXED — SESSION-004 |

---

## Active Blockers (Do NOT resolve unilaterally)

---

## BLK-001: label_provenance String Values Conflict

| Field | Value |
|-------|-------|
| Blocker ID | BLK-001 |
| Severity | 🔴 HIGH |
| Status | **OPEN — chờ mentor** |
| Description | B2 `normalize_label()` returns `'observed'` / `'inferred'`. B1, B3, C1 đều dùng `'observed_flag'` / `'inferred_from_source'`. Pipeline integration sẽ fail schema validation nếu không được resolve. |
| Impact | Không thể integrate B2 output với C1/C2/B3 |
| Proposed solution | Trình B1 Reviewer + Mentor — KHÔNG tự ý thay đổi B2 |
| Required approval | B1 Reviewer + Mentor (DEC-W03-01) |
| Workaround | Các tests và audits dùng B2 strings — documented as PROVISIONAL |

---

## BLK-002: DEC-002 Shared Tail Policy — USER_REPORTED_APPROVAL Only

| Field | Value |
|-------|-------|
| Blocker ID | BLK-002 |
| Severity | 🔴 HIGH |
| Status | **OPEN — USER_REPORTED_APPROVAL (B1 @c125781) ≠ MENTOR_APPROVED** |
| Description | `shared_tail_policy="exclude"` đã implement và chạy được. B1 reviewer đã approve tại commit c125781 (theo user), nhưng chưa có xác nhận document/mentor. Nếu policy thay đổi, cần chạy lại split + leakage tests. |
| Impact | Split artifacts và IDS-ready data chưa finalize |
| Required approval | Mentor formal confirmation |

---

## BLK-003: DEC-003 Binary vs Multiclass — PENDING

| Field | Value |
|-------|-------|
| Blocker ID | BLK-003 |
| Severity | 🟡 MEDIUM |
| Status | **OPEN — PENDING** |
| Description | Chưa chốt: binary (normal vs attack) hay multiclass (normal vs DoS vs Fuzzy vs gear vs RPM). Ảnh hưởng label encoding và IDS contract. |
| Required approval | A2/A3/Mentor |

---

## BLK-004: DEC-004 FL Client Definition — PENDING

| Field | Value |
|-------|-------|
| Blocker ID | BLK-004 |
| Severity | 🟡 MEDIUM |
| Status | **OPEN — PENDING** |
| Description | Cách chia FL clients (theo file, theo thời gian, theo ID?) chưa được chốt. FL partition leakage không thể kiểm tra. |
| Required approval | Mentor + C team |

---

## BLK-005: DEC-005 Schema v2 — USER_REPORTED_APPROVAL Only

| Field | Value |
|-------|-------|
| Blocker ID | BLK-005 |
| Severity | 🟡 MEDIUM |
| Status | **OPEN — USER_REPORTED_APPROVAL (B1 @c125781) ≠ MENTOR_APPROVED** |
| Description | Schema v2 (thêm `label_provenance`, `segment_id`) được B1 approve tại c125781 (theo user). Chưa có xác nhận document/mentor. |
| Required approval | Mentor |

---

## BLK-006: DEC-007 Baseline-A as Default — USER_REPORTED_APPROVAL Only

| Field | Value |
|-------|-------|
| Blocker ID | BLK-006 |
| Severity | 🟡 MEDIUM |
| Status | **OPEN — USER_REPORTED_APPROVAL (B1 @c125781) ≠ MENTOR_APPROVED** |
| Description | Baseline-A (23 features, with can_id_int) là default được B1 approve tại c125781 (theo user). Chưa có xác nhận document/mentor. |
| Required approval | Mentor |

---

## BLK-007: DEC-008 NaN Fill Strategy — PENDING

| Field | Value |
|-------|-------|
| Blocker ID | BLK-007 |
| Severity | 🟡 MEDIUM |
| Status | **OPEN — PENDING** |
| Description | NaN fill cho temporal features (IAT, global_iat...) chưa được chốt. C2 provisional dùng fill=0 nhưng KHÔNG được phê duyệt. B2 không fill NaN (giữ nguyên per DEC-008 pending). |
| Required approval | Mentor |
| Impact | Normalization audit N05 = PROVISIONAL (NaN retained at boundaries; N01–N04/N06 PASS trên non-NaN IAT, nhưng full-dataset transform/export chưa thể chốt khi DEC-008 còn PENDING) |

---

## BLK-008: DEC-W03-04 Normalization Scope — PENDING

| Field | Value |
|-------|-------|
| Blocker ID | BLK-008 |
| Severity | 🟡 MEDIUM |
| Status | **OPEN — PENDING** |
| Description | Chỉ IAT StandardScaler đã được implement và verify. Các features khác (data_0..7, global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat) chưa được chốt normalize hay không. |
| Required approval | Mentor |
| Impact | Normalization verification chỉ PROVISIONAL — không tuyên bố 23 features normalized |

---

## BLK-009: C2 Python Version Claim — UNVERIFIED

| Field | Value |
|-------|-------|
| Blocker ID | BLK-009 |
| Severity | 🔵 LOW |
| Status | **OPEN — UNVERIFIED** |
| Description | C2 report claims Python 3.15.2. Không có stable release nào tên này tính đến 2026-11. Có thể là typo, pre-release, hoặc test environment. Không kết luận là "incompatible" — chỉ UNVERIFIED. |
| Required action | C2 member clarify Python version |

---

## BLK-010: "e main" Untracked File at Repo Root

| Field | Value |
|-------|-------|
| Blocker ID | BLK-010 |
| Severity | 🔵 LOW |
| Status | **INFORMATIONAL — read-only** |
| Description | File `e main` (885 bytes) tồn tại ở repo root — là output của `git branch -a` bị lưu nhầm. Untracked, không phải W03-B2 artifact. |
| Action | Không xóa, không stage, không di chuyển. Báo cáo cho reviewer. |

---

## Summary

| Blocker | Severity | Status | Owner |
|---------|----------|--------|-------|
| BLK-001 | 🔴 HIGH | OPEN | Mentor |
| BLK-002 | 🔴 HIGH | OPEN (needs formal mentor) | Mentor |
| BLK-003 | 🟡 MEDIUM | OPEN | A2/A3/Mentor |
| BLK-004 | 🟡 MEDIUM | OPEN | Mentor/C team |
| BLK-005 | 🟡 MEDIUM | OPEN (needs formal mentor) | Mentor |
| BLK-006 | 🟡 MEDIUM | OPEN (needs formal mentor) | Mentor |
| BLK-007 | 🟡 MEDIUM | OPEN | Mentor |
| BLK-008 | 🟡 MEDIUM | OPEN | Mentor |
| BLK-009 | 🔵 LOW | OPEN | C2 |
| BLK-010 | 🔵 LOW | INFORMATIONAL | — |
