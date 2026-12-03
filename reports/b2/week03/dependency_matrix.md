# Dependency Matrix — SGOD-P1-W03-B2

**Task ID:** SGOD-P1-W03-B2  
**Session ID:** SESSION-001  
**Timestamp:** 2026-11-30T00:50 +07:00  

---

## 1. Python Environment (D:\SGOD\SGOD-B2\.venv)

| Package | Version | Required by | Compatibility |
|---------|---------|-------------|--------------|
| Python | 3.10.11 | All B2 code | ✅ Confirmed |
| pandas | 2.3.3 | pipeline.py, feature_extraction.py, split_strategy.py | ✅ |
| numpy | 2.2.6 | All numerical code | ✅ |
| scikit-learn | 1.7.2 | StandardScaler, pipeline | ✅ |
| pytest | 9.2.0 | Test suite | ✅ |
| scipy | 1.15.3 | Noted in test_report.md | ✅ |
| joblib | 1.6.0 | Noted in test_report.md | ✅ |
| hashlib | stdlib | compute_row_hash | ✅ |
| pickle | stdlib | pipeline save/load | ✅ |

**requirements_w02_b2.txt:** File exists in repo (not fully read in this session — to verify versions match).

---

## 2. Cross-Member Python Version Matrix

| Member | Python | Note |
|--------|--------|------|
| B2 | 3.10.11 | Confirmed via venv |
| C2 | 3.15.2 | Stated in C2_WEEK2_REPORT.md |
| B1 | 3.10+ | Stated in data_dictionary |
| C1, C3, C4 | Unknown | Not verified this session |

> [!WARNING]
> C2 uses Python 3.15.2, B2 uses 3.10.11. Any code shared between them must be compatible with both. Python 3.15.2 may not exist as a stable release (latest stable as of late 2026 ~3.13). This warrants verification.

---

## 3. Schema Dependency Matrix

| Schema Element | B2 W01 | B2 W02 | B1 W03 | B3 W02 | C1 W02 | C2 W02 | C3 W02 |
|----------------|--------|--------|--------|--------|--------|--------|--------|
| timestamp | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| can_id (hex str) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| dlc | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| data_0..data_7 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | C3 uses list |
| flag_raw | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ⚠️ |
| label (0/1) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| attack_type | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ⚠️ |
| source_file | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - |
| source_line | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | - |
| label_provenance | - | PROPOSED | PROPOSED D6 | ✅ optional | ✅ | ✅ optional | - |
| segment_id | - | PROPOSED | PROPOSED D6 | ✅ optional | - | - | - |
| can_id_int | DERIVED | DERIVED | - | - | - | FEATURE | - |

---

## 4. Feature Dependency Matrix (Baseline A/B)

| Feature | B2 source | C2 order | Consistent? |
|---------|-----------|----------|-------------|
| can_id_int | pipeline.py hex→int | Position 1 | ✅ |
| dlc | raw | Position 2 | ✅ |
| data_0..data_7 | raw hex bytes | Position 3–10 | ✅ |
| payload_mask_0..7 | extract_payload() | Position 11–18 | ✅ |
| inter_arrival_time | segment_context() | Position 19 | ✅ |
| global_iat | segment_context() | Position 20 | ✅ |
| can_id_freq_1s | feature_extraction | Position 21 | ✅ |
| rolling_mean_iat | feature_extraction | Position 22 | ✅ |
| rolling_std_iat | feature_extraction | Position 23 | ✅ |

**Baseline-A: 23 features** ✅ Consistent B2 ↔ C2  
**Baseline-B: 22 features** (minus can_id_int) ✅ Consistent B2 ↔ C2  

---

## 5. Data Flow Dependencies

```
Raw Files (D:\SGOD\SGOD-B2\)
    ↓ SHA-256 verified by B1 (27/11/2026)
    ↓ 
B2 parser (pipeline.py) → 16-col schema
    ↓
B2 segmentation (segment_utils.py) → segment_id, IAT
    ↓
B2 split strategy (split_strategy.py) → train/val/test + purge + shared_tail
    ↓
B2 feature extraction (feature_extraction.py) → 23/22 features
    ↓ [SCALER NOT YET FITTED ON REAL DATA]
B2 scaler (PreprocessingPipeline.fit(train_df)) → IAT normalized
    ↓
Tensor output (C2 contract: float32 X, int64 y)
    ↓
FL clients (C partition plan — PENDING)
```

**Current state:** Pipeline works end-to-end on fixtures. Full-data pipeline not run this session.

---

## 6. Test Dependencies

| Test file | Depends on | Mock/fixture? |
|-----------|-----------|--------------|
| test_w02_b2.py | pipeline.py, split_strategy.py, feature_extraction.py | Synthetic fixtures |
| test_regression_and_fixes.py | split_strategy.py, validate_leakage.py | Synthetic fixtures |
| test_b1_gap.py | segment_utils.py, feature_extraction.py | Synthetic fixtures |
| All tests | numpy, pandas, pytest | ✅ installed |

**None of the 71 tests depend on real HCRL dataset** — all use synthetic fixtures. ✅ Fast and reproducible.

---

## 7. Missing Dependencies / BLOCKED

| Dependency | Needed for | Status |
|------------|-----------|--------|
| Approved schema v2 (DEC-005) | Normalization spec, labeling | PENDING MENTOR |
| Approved feature order (DEC-007) | Tensor contract | PENDING MENTOR |
| Approved shared_tail_policy (DEC-002) | Split reproducibility | PENDING MENTOR |
| FL partition plan (D5) | FL partition leakage check | PENDING MENTOR/C |
| Binary vs multiclass decision (D4) | Label encoding | PENDING MENTOR |
| C1 output pipeline | Normalization compatibility | PENDING C1 delivery |
| A3 scaler spec | Normalization rules | PENDING A3 delivery |
