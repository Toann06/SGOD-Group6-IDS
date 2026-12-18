# README — SGOD-P2-W04-B2: FL Partition Validation & Client Distribution

**Task ID:** SGOD-P2-W04-B2 | **REQ:** REQ-05<br>
**Branch:** `feature/P2-W4-B2-partition-validation`<br>
**Owner:** B2 | **Reviewer:** B1

---

## 1. Overview

This module independently validates Federated Learning (FL) client partitions against global split membership (`train`, `val`, `test`, `purged`, `excluded_shared_tail`) using canonical Stage 1 observation identity `(source_file, source_line)` (`0-based`) and computes per-client and aggregate class/sample distributions.

Both **MOCK** (`seed=42`, deterministic synthetic fixture) and **REAL** (B1 `v1.1.0` `partition_map.json` + `client_*.npy` + `index.npz`) modes are supported.

---

## 2. Architecture & Memory Strategy

- **Legacy / Mock & Generic JSON/CSV Path (`src/federated/partition_validator.py`, `contracts.py`):**
  Validates small/medium JSON or CSV fixtures using `ObservationId = Tuple[str, int]`.
- **Real Data Packed Int64 Path (`src/federated/packed_validator.py`):**
  Processes `17,558,346` index rows and `9,777,415` partitioned train rows using vectorized NumPy operations on packed `int64` keys `(source_id << 32) | source_line`, sorted `np.searchsorted` lookups, and a single `uint8` coverage/overlap bitmask (`~17.6 MB`), keeping peak RSS around **~647 MB** and runtime at **~2.8–3.1s per scenario** on Windows 64-bit.

---

## 3. Validation Status Definitions & Exit Codes

| Status | Meaning |
|---|---|
| `PASS` | Check passed with complete, verified supporting evidence (`21/21` checks `PV01`–`PV21`). |
| `FAIL` | Check failed due to detected leakage, structural error, checksum mismatch, or contract violation. |
| `WARNING` | Non-fatal anomaly or soft concern (e.g., partial train coverage when permitted by `PartitionContract`). |
| `NOT_VERIFIABLE` | Required membership or metadata evidence is missing or incomplete; **never** falls back to `PASS`. |
| `NOT_APPLICABLE` | Check does not apply under the configured `PartitionContract`. |

### Exit Codes
- `0`: `PASS` or `WARNING`
- `1`: `FAIL`
- `2`: `NOT_VERIFIABLE` (missing or incomplete membership evidence)
- `3`: Input or configuration error

---

## 4. CLI Usage on Windows

```powershell
# 1. Run deterministic synthetic mock validation & distribution export
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m src.federated.cli --mode mock --seed 42 --output-dir results/federated/week04/mock

# 2. Run validation on a real B1 v1.1.0 scenario
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m src.federated.cli `
  --mode real `
  --b1-scenario-dir D:\SGOD\SGOD-B2\inputs\week04\b1\partitions\v1\iid_K5_seed42 `
  --membership-file D:\SGOD\SGOD-B2\inputs\week04\b1\index\index.npz `
  --expected-dataset-hash 4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b `
  --output-dir results/federated/week04/real/iid_K5_seed42

# 3. Run unit & regression tests
D:\SGOD\SGOD-B2\.venv\Scripts\python.exe -m pytest tests/federated tests/preprocessing tests/unit/data_validation -q
```

---

## 5. Output Artifacts

Each scenario directory (`results/federated/week04/mock/` or `results/federated/week04/real/<scenario>/`) contains:
- `partition_audit.json`, `leakage_audit.json`, `partition_validation_report.md`
- `client_distribution.json`, `client_distribution.csv`, `client_distribution_summary.md`
- `sample_count_per_client.svg`, `class_distribution.svg`
- (Real packed mode) `input_integrity_audit.json`, `execution_summary.json`, `provenance.json`, `runtime_metrics.json`
- Cross-scenario summary: `results/federated/week04/real/real_scenarios_summary.{json,md}`

---

## 6. Limitations & Handoff

- **Verified Real Scenarios (3/3 Core):** `iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, and `time_K5_seed42` all passed `21/21` checks (`0` leakage, `0` overlap, `100%` train coverage).
- **Not Delivered Locally:** Other 5 Dirichlet alpha variants (`a1.0`, `a0.1`, etc.) listed on B1 branch `c566c63` were not included in `B1_for_B2_clients_core3.zip` and remain `NOT_VERIFIABLE` locally until provided.
- **Pending Decisions:** `DEC-002`, `DEC-003`, `DEC-004`, `DEC-008`, and `W04-A1` model interface remain pending formal mentor/team confirmation.
