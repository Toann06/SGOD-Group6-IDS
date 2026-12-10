# README — SGOD-P2-W05-B2: Client Materializer, Label Alignment & Local PyTorch DataLoader

**Task ID:** SGOD-P2-W05-B2 | **REQ:** REQ-05
**Branch:** `feature/P2-W5-B2-local-dataloader`
**Owner:** Huỳnh Nhật Huy — B2 | **Reviewer:** B1

---

## 1. Overview

This module materializes B1 client partitions (`client_*.npy` + `index.npz`, `0-based` packed `int64` keys) into memory-mapped client shards (`X.npy`, `y.npy`, `keys.npy`, `client_manifest.json`), verifies `100%` row-for-row label alignment, and provides `LocalClientDataset` + `create_client_dataloader` for PyTorch local FL training.

- **Feature Profile:** `hcrl_frame_18` (`float32 (N_k, 18)`: `can_id_int, dlc, data_0..7, payload_mask_0..7`).
- **Task Modes (Zero `X.npy` Duplication):** Canonical `y.npy` (`int64`, `0..4`) supports `task_mode="multiclass"` (`C=5`, preserving global class IDs even when a client lacks classes) and `task_mode="binary"` (`C=2`, derived as `y != 0`).
- **Real-Data Coverage:** Verified on all `3` delivered B1 core scenarios (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`; `9,777,415` train rows/scenario, `15/15` clients, `0` mismatches, `0` leakage). Remaining 5 Dirichlet scenarios are `NOT_VERIFIABLE` locally.

---

## 2. Environment Setup (Windows)

```powershell
# Dedicated W05 environment (Python 3.10.11, CPU PyTorch 2.6.0+cpu)
& "D:\Program Files\Python\Python310\python.exe" -m venv D:\SGOD\SGOD-B2\.venv-w05
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -m pip install -r D:\SGOD\SGOD-Group6-IDS\requirements_w02_b2.txt "pyyaml>=6.0" "matplotlib>=3.5.0" "requests>=2.28.0"
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -m pip install "torch>=2.0,<2.7" --index-url https://download.pytorch.org/whl/cpu -c D:\SGOD\SGOD-Group6-IDS\requirements_w02_b2.txt
```

---

## 3. API Usage

```python
from src.federated.client_materializer import materialize_b1_scenario
from src.federated.label_alignment import verify_client_label_alignment
from src.federated.local_dataloader import create_client_dataloader, compute_dataloader_accounting

# 1. Stream raw HCRL + B1 partition into external mmap shards (outside Git)
mat = materialize_b1_scenario(
    raw_dir=r"D:\SGOD\SGOD-B2",
    b1_scenario_dir=r"D:\SGOD\SGOD-B2\inputs\week04\b1\partitions\v1\label_K5_a0.5_nsiid_seed42",
    index_npz_path=r"D:\SGOD\SGOD-B2\inputs\week04\b1\index\index.npz",
    output_dir=r"D:\SGOD\SGOD-B2\outputs\week05\full\label_K5_a0.5_nsiid_seed42",
    expected_dataset_hash="4914f525298a07fbfa8e3388b528afb3eeecbe09fa4d09653efb178617bb4b4b",
)

# 2. Verify exhaustive label alignment against index.npz
la = verify_client_label_alignment(
    r"D:\SGOD\SGOD-B2\outputs\week05\full\label_K5_a0.5_nsiid_seed42\label-04",
    index_npz_path=r"D:\SGOD\SGOD-B2\inputs\week04\b1\index\index.npz",
)
assert la["overall_status"] == "PASS"

# 3. Create deterministic PyTorch DataLoader (num_workers=0 default on Windows)
loader = create_client_dataloader(
    r"D:\SGOD\SGOD-B2\outputs\week05\full\label_K5_a0.5_nsiid_seed42\label-04",
    task_mode="multiclass",  # or "binary"
    batch_size=256,
    shuffle=True,
    seed=42,
)
acct = compute_dataloader_accounting(loader.dataset.n_k, batch_size=256, drop_last=False)
```

---

## 4. Verification Commands

```powershell
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/federated/test_client_materializer_and_alignment.py tests/federated/test_local_dataloader.py -v
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/federated tests/preprocessing tests/unit/data_validation -q
```

---

## 5. Known Limitations & Pending External Dependencies

- **Upstream `datetime.UTC` (`Python >= 3.11`):** `models/w04_a2/mlp_baseline.py:23` and `training/w04_a3/eval_cfg0_vs_cfga.py:9` fail import on Python `3.10.11` (`tests/w04_a2`, `tests/w04_a3`, `tests/test_fl_server.py`).
- **`source_line` Offset:** B1/B2 use `0-based` `source_line`; C1/C2 use `1-based` (`convert_c1_line_to_b1()` provided for boundary conversion).
- **Pending Milestones & Decisions:** `17/12` A→B model checkpoint/API, `19/12` B+C FL round (`flwr` deferred), `DEC-002..009`, `D-02`, `D-05`, and 5 undelivered B1 scenarios.
