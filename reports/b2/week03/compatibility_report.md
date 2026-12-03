# Compatibility Report — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Session ID:** SESSION-001  
**Timestamp:** 2026-11-30T00:50 +07:00  

---

## 1. Schema Compatibility

### 1.1 Column Count Discrepancy

| Source | Column Count | Columns Listed |
|--------|-------------|---------------|
| B2 `SCHEMA_COLS` in pipeline.py | 15 | timestamp, can_id, dlc, data_0..7, flag_raw, label, attack_type, source_file, source_line |
| B2 actual parsed output | 16 | +can_id_int (derived during parse) |
| B1 data_dictionary v1 | 18 | 16 B2 + label_provenance + segment_id (proposed) |
| B3 manifest mandatory_b2_columns | 16 | Confirms 16 (without label_provenance, segment_id) |
| C1 COLUMNS tuple | 17 | 16 + label_provenance |

**FINDING:** `SCHEMA_COLS` in `pipeline.py` lists 15, but parse functions return 16-field dict (includes `can_id_int`). B1 and B3 both confirm 16 as the mandatory B2 contract. This is a documentation discrepancy, not a code bug.

**STATUS:** PARTIALLY VERIFIED — code is consistent, documentation has discrepancy.

### 1.2 label_provenance String Values

| Source | Value for CSV | Value for TXT |
|--------|--------------|--------------|
| B2 `normalize_label()` | `'observed'` | `'inferred'` |
| B3 `labeled_sample_spec.md` | `'observed_flag'` | `'inferred_from_source'` |
| C1 `c1_cleaner.py` | `'observed_flag'` | `'inferred_from_source'` |
| B1 data_dictionary | `'observed_flag'` | `'inferred_from_source'` |

> [!CAUTION]
> **INCOMPATIBILITY DETECTED:** B2 uses short values (`'observed'`, `'inferred'`). B1, B3, C1 all use long values (`'observed_flag'`, `'inferred_from_source'`). This will cause schema validation failures at integration unless one party changes their implementation.
>
> **Action required:** This must NOT be resolved unilaterally by B2. Needs reviewer/mentor decision.

**STATUS:** CONFLICT — requires B1 reviewer confirmation or mentor decision.

---

## 2. Feature Extraction Compatibility

### 2.1 B2 vs C2 feature_extraction.py

| Aspect | B2 (src/preprocessing/) | C2 (scripts/w02_b2/ copy) | Compatible? |
|--------|-------------------------|---------------------------|-------------|
| Frame features (with_id) | 18 (can_id_int+dlc+data+mask) | 18 (same) | ✅ |
| Frame features (without_id) | 17 (dlc+data+mask) | 17 (same) | ✅ |
| Temporal features | 5 | 5 | ✅ |
| Baseline-A total | 23 | 23 | ✅ |
| Baseline-B total | 22 | 22 | ✅ |
| Feature order | can_id_int, dlc, data_0..7, mask_0..7, IAT features | Same | ✅ |
| IAT window | 10 frames | 10 frames | ✅ |
| Freq window | 1.0 seconds | 1.0 seconds | ✅ |
| EXCLUDED_FIELDS | flag_raw, label, attack_type, source_file, source_line, label_provenance, segment_id | Same | ✅ |

**STATUS:** VERIFIED — B2 feature extraction consistent with C2 integration.

### 2.2 C2 Normalization Gap

C2 report explicitly states: "No train/val/test split, purge gap, shared-tail exclusion, imputer/scaler, or FL partitioning implemented."  
NaN fill: temporal NaN → 0 (PROVISIONAL, not approved by B2/A3).

**STATUS:** NOT APPLICABLE for W02. This is W03-B2's work scope.

---

## 3. CAN ID Validation Compatibility

| Source | Max CAN ID | Bits |
|--------|-----------|------|
| B2 `parse_csv_row` | No explicit upper limit | Standard CAN |
| B1 measured data | 0x690 (DoS/gear/RPM/normal), 0x7FF (Fuzzy) | 11-bit |
| C1 `c1_cleaner.py` | `int(can_id, 16) <= 0x1FFFFFFF` | 29-bit |
| B1 validation V06 | ≤ 0x7FF | 11-bit |

> [!WARNING]
> **INCOMPATIBILITY:** C1 accepts 29-bit CAN IDs. B1 validates against 11-bit. For the HCRL dataset, actual max is 0x7FF (Fuzzy) or 0x690 (others), so this is not a data-breaking issue in practice, but the validation rules are different.
>
> This should be noted but not resolved unilaterally.

**STATUS:** PARTIALLY VERIFIED — not a practical concern for HCRL data, but validation rule gap exists.

---

## 4. Split and Shared Tail Compatibility

| Component | Implementation | DEC-002 |
|-----------|---------------|---------|
| B2 split_strategy.py | `shared_tail_policy="exclude"` as DEFAULT | Implements proposed policy |
| B3 manifest | `shared_tail_policy: "exclude (PROPOSED; DEC-002 pending approval)"` | Same |
| B1 data_dictionary | Shared tail excluded in simulation | Same |
| C2 | No split implemented | N/A |
| C1 | No split mentioned | N/A |

**STATUS:** CONSISTENT across all parties — all acknowledge DEC-002 pending, all use exclude as default.

---

## 5. Tensor Contract Compatibility (B2 → C2 → A2)

| Contract element | B2 produces | C2 expects | A2 contract | Compatible? |
|-----------------|-------------|-----------|-------------|-------------|
| X dtype | float32 (after scaler) | float32 | float32 | ✅ |
| y dtype | int64 | int64 | int64 | ✅ |
| Feature count (baseline_a) | 23 | 23 | 23 | ✅ |
| Feature count (baseline_b) | 22 | 22 | 22 | ✅ |
| NaN handling | segment boundary → NaN | fill 0 (provisional) | Finite required | ⚠️ PROVISIONAL |

**STATUS:** PROVISIONALLY COMPATIBLE — NaN fill strategy for temporal features is PROVISIONAL and not yet approved.

---

## 6. Validation Rules Overlap (B2 vs C3)

| Rule | B2 `validate_row()` | C3 validator | Overlap? |
|------|---------------------|-------------|---------|
| Required fields | timestamp, can_id, dlc, data_0..7, flag_raw, label, label_provenance, attack_type, source_file, source_line | Timestamp, CAN ID, DLC, Payload, Label | OVERLAP |
| Timestamp | finite float | numeric, non-negative | OVERLAP |
| CAN ID | hex regex | hex format | OVERLAP |
| DLC | 0–8 int | 0–8 int | OVERLAP |
| Payload | per-DLC byte check | list length check | OVERLAP (different structure) |
| Label | {0, 1} | {0, 1} | OVERLAP |

**RECOMMENDATION:** W03-B2 should reference C3 validator's existing functionality to avoid re-implementation. However, C3 uses a different record structure (payload as list vs data_0..7 columns), so direct reuse requires adapter.

**STATUS:** PARTIALLY VERIFIED — overlap documented, adapter needed for direct reuse.

---

## 7. Summary Table

| Item | Status | Priority |
|------|--------|---------|
| label_provenance string values | CONFLICT (B2 vs B1/B3/C1) | HIGH — needs mentor/reviewer |
| Feature count and order | COMPATIBLE ✅ | - |
| Schema column count (doc) | DISCREPANCY (doc bug) | LOW |
| CAN ID validation range | INCOMPATIBLE (C1 29-bit vs B1 11-bit) | LOW for HCRL data |
| Shared tail policy | CONSISTENT ✅ | - |
| NaN fill for temporal features | PROVISIONAL ⚠️ | MEDIUM — needs approval |
| Python version (C2 vs B2) | INCOMPATIBLE (3.15.2 vs 3.10.11) | HIGH — verify C2 version claim |
| Tensor contract (dtype/shape) | COMPATIBLE ✅ | - |
| Normalization | NOT IMPLEMENTED anywhere | HIGH — W03 B2 scope |
| Split reproducibility | IMPLEMENTED in B2, not in C2 | - |
