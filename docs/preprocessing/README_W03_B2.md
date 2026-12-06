# README — SGOD-P1-W03-B2: Data Verification & Preprocessing Pipeline

**Task ID:** SGOD-P1-W03-B2 | **REQ:** REQ-02  
**Branch:** `feature/P1-W3-B2-data-verification`  
**Base commit:** `8475375d0407401517f232e1209a2ba13bf452d7`  
**Pipeline lock:** 04/12/2026 | **Acceptance:** 05–06/12/2026  
**Owner:** B2 | **Reviewer:** B1  

---

## 1. Mục tiêu (Scope)

W03-B2 thực hiện 4 nhiệm vụ kiểm chứng trên dataset HCRL Car-Hacking CAN Bus:

1. **F1 — Leakage verification:** Kiểm tra 10 loại data leakage (L01–L10).
2. **F2 — Split reproducibility:** Đảm bảo train/val/test split hoàn toàn tái lập.
3. **F3 — Dataset versioning:** Ghi nhận SHA-256 và identity hash cho 5 file raw.
4. **F4 — Normalization verification:** Kiểm chứng IAT StandardScaler fit-on-train.

> [!IMPORTANT]
> Đây là **verification task** — không phải data processing task. Không có dataset mới được release. Các pending decisions (DEC-002/003/004/005/007/008/DEC-W03-04/BLK-001) chưa được giải quyết và phải chờ mentor.

---

## 2. Prerequisites

### 2.1 Python Environment

```
Python: 3.10.11
Venv: D:\SGOD\SGOD-B2\.venv
Executable: D:\SGOD\SGOD-B2\.venv\Scripts\python.exe
```

Packages cần thiết:
```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
pytest>=7.0.0
```

### 2.2 Dataset

```
Dataset directory: D:\SGOD\SGOD-B2\
```

| File | Size | SHA-256 |
|------|------|---------|
| `DoS_dataset.csv` | 190,058,708 bytes (181.25 MB) | `09bf3136...` |
| `Fuzzy_dataset.csv` | 198,520,767 bytes (189.32 MB) | `a0e78dff...` |
| `gear_dataset.csv` | 230,320,414 bytes (219.65 MB) | `b4eba436...` |
| `RPM_dataset.csv` | 239,581,936 bytes (228.48 MB) | `6718c6cb...` |
| `normal_run_data.txt` | 87,371,776 bytes (83.32 MB) | `efbbafbf...` |

**Dataset identity hash:** `4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b`

> [!NOTE]
> HCRL CSV files (`DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`) có **không có header**. Khi đọc bằng `pd.read_csv()`, phải dùng `header=None, names=[...]`.

### 2.3 Repository

```
Workspace: D:\SGOD\SGOD-Group6-IDS
Branch: feature/P1-W3-B2-data-verification
```

---

## 3. Cấu trúc thư mục

```
D:\SGOD\SGOD-Group6-IDS\
├── src/preprocessing/
│   ├── pipeline.py                    # W02 — parse_csv_row, parse_txt_row
│   ├── split_strategy.py              # W02 — assign_split_groups
│   ├── validate_leakage.py            # W02 — check_observation_identity_overlap, etc.
│   ├── feature_extraction.py          # W02 — extract_all_features
│   └── tools/                         # W03-B2 NEW
│       ├── dataset_manifest.py        # F3: SHA-256 + identity hash
│       ├── split_manifest.py          # F2: Split reproducibility
│       ├── leakage_audit.py           # F1: 10 leakage checks
│       └── normalization_audit.py     # F4: IAT scaler verification
├── tests/preprocessing/
│   ├── test_w02_b2.py                 # W02 regression — 49 tests
│   ├── test_regression_and_fixes.py   # W02 regression — 17 tests
│   ├── test_b1_gap.py                 # B1 gap detection — 5 tests
│   ├── test_w03_b2_dataset_manifest.py  # F3 — 25 tests
│   ├── test_w03_b2_ids_contract.py      # F5 IDS contract — 16 tests
│   ├── test_w03_b2_leakage_audit.py     # F1 — 15 tests
│   ├── test_w03_b2_normalization.py     # F4 — 16 tests
│   └── test_w03_b2_split_manifest.py    # F2 — 19 tests
├── results/preprocessing/week03/
│   ├── raw_sha256.json                # SHA-256 cho 5 raw files
│   ├── dataset_manifest.json          # Dataset manifest + implementation_fingerprint
│   ├── leakage_audit.json             # Leakage audit report (50k DoS sample)
│   ├── leakage_audit_multisource.json # Leakage audit report (55k across 5 files + shared-tail)
│   ├── split_manifest.json            # Split manifest (Reproducible=True, attack/normal counts)
│   ├── normalization_audit.json       # Normalization audit report (N01-N06, real IAT)
│   ├── run_normalization_audit.py     # Normalization runner (uses SGOD_DATA_DIR)
│   ├── run_leakage_audit_multisource.py # Multi-source + shared-tail runner
│   ├── create_provisional_ids_sample.py # Provisional IDS contract sample generator
│   └── provisional_ids_sample/        # Provisional X/y .npy + NOT_READY_FOR_TRAINING.txt
└── reports/b2/week03/
    ├── input_audit.md
    ├── gap_analysis.md
    ├── decision_log.md
    ├── implementation_plan.md
    ├── dependency_matrix.md
    ├── compatibility_report.md
    ├── BLOCKERS.md
    ├── NEXT_ACTION.md
    ├── baseline_test_results.txt
    ├── test_results_session4.txt
    ├── test_results_session7.txt
    ├── test_results_session8.txt
    ├── SESSION_LOG.md
    ├── PROGRESS.md
    ├── CHECKPOINT.json
    ├── recovery_report.md
    ├── remediation_recovery_report.md
    ├── final_quality_audit.md
    ├── final_test_report.md
    └── integration_handoff.md
```

---

## 4. Hướng dẫn tái lập (Reproduction Guide)

### Bước 1: Cài đặt môi trường

```powershell
cd D:\SGOD\SGOD-Group6-IDS
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m pip list | Select-String "pandas|numpy|scikit|pytest"
```

### Bước 2: Chạy toàn bộ test suite

```powershell
cd D:\SGOD\SGOD-Group6-IDS
$env:SGOD_DATA_DIR="D:\SGOD\SGOD-B2"
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m pytest tests\preprocessing -v --tb=short
```

**Kết quả mong đợi:** `162 passed` (71 W02 regression + 91 W03) trong khoảng 3–5 giây.

### Bước 3: Tái tạo dataset manifest (F3)

```powershell
cd D:\SGOD\SGOD-Group6-IDS
$env:SGOD_DATA_DIR="D:\SGOD\SGOD-B2"
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m src.preprocessing.tools.dataset_manifest --data-dir $env:SGOD_DATA_DIR --repo-root D:\SGOD\SGOD-Group6-IDS --out results\preprocessing\week03\dataset_manifest.json
```

### Bước 4: Chạy leakage audit (F1 — 50k sample + 5-source/shared-tail)

```powershell
cd D:\SGOD\SGOD-Group6-IDS
$env:SGOD_DATA_DIR="D:\SGOD\SGOD-B2"
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m src.preprocessing.tools.leakage_audit --data-dir $env:SGOD_DATA_DIR --sample-size 50000 --out results\preprocessing\week03\leakage_audit.json
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe results\preprocessing\week03\run_leakage_audit_multisource.py
```

### Bước 5: Chạy split manifest (F2 — reproducibility test)

```powershell
cd D:\SGOD\SGOD-Group6-IDS
$env:SGOD_DATA_DIR="D:\SGOD\SGOD-B2"
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m src.preprocessing.tools.split_manifest --data-dir $env:SGOD_DATA_DIR --sample-size 50000 --out-dir results\preprocessing\week03 --dataset-identity-hash 4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b
```

### Bước 6: Chạy normalization audit (F4)

```powershell
cd D:\SGOD\SGOD-Group6-IDS
$env:SGOD_DATA_DIR="D:\SGOD\SGOD-B2"
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe results\preprocessing\week03\run_normalization_audit.py
```

---

## 5. Kết quả kiểm thử thực tế

### Test suite (2026-12-01, SESSION-009)

```
Platform: win32, Python 3.10.11, pytest 9.2.0
162 collected → 162 passed in 3.86s

W02 regression: 71/71 PASS ✅ (49 + 17 + 5)
W03 new tests:  91/91 PASS ✅ (25 + 16 + 15 + 16 + 19)
```

### Leakage audit (50k DoS sample + 55k 5-source/shared-tail)

| Check | Status | Mô tả |
|-------|--------|-------|
| L01 | ✅ PASS | No observation identity overlap between splits |
| L02 | 🔵 PROVISIONAL | Cross-file payload duplicates (expected for periodic CAN frames) |
| L03 | ✅ PASS | Shared-tail rows correctly excluded (`excluded_shared_tail=5,000` trên tail sample) |
| L04 | ✅ PASS | Temporal ordering (`train < val < test`) |
| L05 | ✅ PASS | Purge boundary integrity |
| L06 | ✅ PASS | Window boundary / inter-chunk temporal continuity (contiguous purge gap calibrated) |
| L07 | ✅ PASS | Temporal feature reset at split boundaries |
| L08 | ⚠️ NOT_VERIFIED (CLI raw) / ✅ N01 PASS | Raw-split CLI không extract IAT; IAT scaler train-only fit đã verify thực tế tại `normalization_audit.json` (N01=PASS) |
| L09 | ✅ PASS | Label/metadata exclusion from features |
| L10 | 🔵 PROVISIONAL | CAN ID shortcut risk — informational |

**Overall: PASS_PARTIAL** — không có FAIL. Đây là **sample-based verification** (`DoS_dataset.csv` 50k và 5-source 55k), chưa phải full-dataset scan.

### Normalization audit (20k DoS sample, real `inter_arrival_time`)

| Check | Status | Mô tả |
|-------|--------|-------|
| N01 | ✅ PASS | Scaler fit train only — mean/std match (`train_n=14,621`) |
| N02 | ✅ PASS | Transform val/test does not refit scaler |
| N03 | ✅ PASS | Scaler save/load (`iat_scaler_provisional.pkl`) — identical transform |
| N04 | ✅ PASS | Feature order preserved after transform |
| N05 | 🔵 PROVISIONAL | NaN fill strategy — DEC-008 PENDING (NaN retained, not filled with 0) |
| N06 | ✅ PASS | No near-constant numeric features in train sample |

### Split reproducibility (50k sample)

```
Reproducible: True ✅
  train: MATCH (count=32,794)
  val:   MATCH (count=7,725)
  test:  MATCH (count=9,015)
  purged: MATCH (count=466)
  excluded_shared_tail: MATCH (count=0)
```

### Dataset manifest

```
5/5 files verified ✅
B1 reference match: True ✅
Dataset identity hash: 4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b
```

---

## 6. Schema (Baseline-A: 23 features)

| # | Feature | Type | Normalized |
|---|---------|------|-----------|
| 1 | `can_id_int` | int | No (by design) |
| 2 | `dlc` | int | No (by design) |
| 3–10 | `data_0`..`data_7` | int | Pending DEC-W03-04 |
| 11–18 | `payload_mask_0`..`payload_mask_7` | binary | No (not needed) |
| 19 | `inter_arrival_time` | float | ✅ StandardScaler (train-only, PROVISIONAL) |
| 20 | `global_iat` | float | Pending DEC-W03-04 |
| 21 | `can_id_freq_1s` | float | Pending DEC-W03-04 |
| 22 | `rolling_mean_iat` | float | Pending DEC-W03-04 |
| 23 | `rolling_std_iat` | float | Pending DEC-W03-04 |

> [!WARNING]
> **Không interpret là "23 features đã được normalize"** — chỉ có IAT StandardScaler được kiểm chứng. DEC-W03-04 (normalization scope) vẫn PENDING.

---

## 7. Pending Decisions (Không giải quyết đơn phương)

| Decision ID | Nội dung | Status | Chờ |
|------------|---------|--------|-----|
| DEC-002 | shared_tail_policy (exclude/train/isolate) | USER_REPORTED_APPROVAL (B1 @c125781) — chờ mentor | Mentor |
| DEC-003 | Binary vs multiclass classification | PENDING | Mentor |
| DEC-004 | FL client definition | PENDING | Mentor |
| DEC-005 | Schema v2 | USER_REPORTED_APPROVAL (B1 @c125781) — chờ mentor | Mentor |
| DEC-007 | Baseline-A as default | USER_REPORTED_APPROVAL (B1 @c125781) — chờ mentor | Mentor |
| DEC-008 | NaN fill strategy | PENDING | Mentor |
| DEC-W03-04 | Normalization scope (which features) | PENDING | Mentor |
| BLK-001 | label_provenance strings alignment | OPEN | Mentor + all teams |

---

## 8. Hạn chế và ghi chú

### 8.1 "e main" file

File `e main` (885 bytes) tồn tại ở repo root — là output của lệnh `git branch -a` bị lưu nhầm. File này không phải git artifact, chưa được stage, và **không được xóa, di chuyển, hoặc stage**. Đã báo cáo cho reviewer.

### 8.2 Leakage audit sample

Leakage audit chạy trên 50k rows `DoS_dataset.csv` (`leakage_audit.json`) và 55k rows across 5 files (`leakage_audit_multisource.json`: 10k head mỗi CSV + 5k tail `DoS_dataset.csv` + 10k `normal_run_data.txt`). Đây là **sample-based verification**, không phải full-dataset scan (~17.56M rows). L01/L03/L04/L05/L06/L07/L09 đều PASS; L08 trả về NOT_VERIFIED trong raw-split CLI vì raw CSV chưa có `inter_arrival_time` (đã verify thực tế qua N01=PASS trong `normalization_audit.json`).

### 8.3 Normalization scope

Chỉ `inter_arrival_time` được kiểm chứng (StandardScaler fit on train, transform on val/test). **Không có IDS-ready dataset được release** khi DEC-008 và DEC-W03-04 còn pending.

### 8.4 Label provenance

B2 dùng strings `'observed'`/`'inferred'`; B1/B3/C1 dùng `'observed_flag'`/`'inferred_from_source'`. BLK-001 phải được giải quyết ở cấp team trước khi integration.

---

## 9. Integration Handoff

### Cho B1 (Reviewer):

- Tất cả 162 tests đều PASS (71 W02 regression + 91 W03)
- Dataset SHA-256 khớp 100% với B1 reference + có `implementation_fingerprint`
- Leakage audit: L01/L03/L04/L05/L06/L07/L09 PASS (50k DoS + 55k 5-source/shared-tail); N01-N04/N06 PASS
- Split reproducible: tất cả splits match giữa 2 runs, `attack`/`normal` counts đầy đủ
- Pending: BLK-001, DEC-002/003/004/005/007/008/DEC-W03-04 cần mentor confirmation trước IDS release

### Cho B3 (FL):

- Split strategy: assign_split_groups() với shared_tail_policy="exclude" (DEC-002 USER_REPORTED_APPROVAL)
- Split ratio: ~65.6% train / ~15.5% val / ~18.0% test (trên 50k sample DoS)
- Observation identity: (source_file, source_line) tuple — deterministic và tái lập
- FL partition: DEC-004 PENDING — không có FL-specific split được tạo

### Cho các teams khác:

- Không có file dataset mới (không staged/committed)
- Raw files tại D:\SGOD\SGOD-B2\ không bị thay đổi
- Tools tại `src/preprocessing/tools/` có thể import và dùng như module
