# Environment Setup Report — SGOD-P2-W05-B2

**Date:** 2026-12-10
**Branch:** `feature/P2-W5-B2-local-dataloader` (`e798359e63363270f9698e6fd7ecae1595a3d143`)
**Status:** `FUNCTIONAL_AND_VERIFIED` (CPU-only PyTorch + B2 constraints; Flower deferred)

---

## 1. Environment Summary

| Property | Value |
|---|---|
| **Dedicated W05 Venv** | `D:\SGOD\SGOD-B2\.venv-w05` |
| **Python Executable** | `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe` |
| **Python Version & Arch** | `3.10.11` (`64bit`, `WindowsPE` / `AMD64`) |
| **Base Interpreter** | `D:\Program Files\Python\Python310\python.exe` |
| **Isolation Check** | `sys.prefix != sys.base_prefix` (`True`) |
| **Existing W04 Venv** | `D:\SGOD\SGOD-B2\.venv` (untouched) |
| **PyTorch Installation Source** | `https://download.pytorch.org/whl/cpu` (`torch==2.6.0+cpu`, CPU-only, `cuda_available=False`) |
| **Dependency Consistency** | `python -m pip check` -> `No broken requirements found.` (exit `0`) |
| **Venv Disk Usage** | `1,553.68 MB` (`~1.52 GB`); `D:\` free space after setup: `59.60 GB` (was `61.21 GB`) |

---

## 2. Manifest Alignment

- `requirements_w02_b2.txt` constraints satisfied exactly:
  - `numpy==2.2.6` (`>=1.24.0,<=2.2.6`)
  - `pandas==2.3.3` (`>=2.0.0,<=2.3.3`)
  - `scikit-learn==1.7.2` (`>=1.3.0,<=1.7.2`)
  - `scipy==1.15.3` (`>=1.10.0,<=1.15.3`)
  - `joblib==1.6.0` (`>=1.3.0,<=1.6.0`)
  - `pytest==9.2.0` (`>=7.0.0,<=9.2.0`)
- Additional `requirements.txt` packages installed:
  - `torch==2.6.0+cpu` (`>=1.12.0`)
  - `PyYAML==6.0.4` (`>=6.0`)
  - `matplotlib==3.10.9` (`>=3.5.0`)
  - `requests==2.34.2` (`>=2.28.0`)
- Deferred: `flwr` (deferred to B+C FL integration milestone `19/12`, not listed in `requirements.txt`).
- Full pinned list saved in `reports/b2/week05/environment_dependency_versions.txt`.

---

## 3. PyTorch & DataLoader Smoke Test (Synthetic Data Only)

Executed with `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -` (exit `0`):
- Imported `numpy`, `pandas`, `sklearn`, `scipy`, `joblib`, `pytest`, `torch`, `yaml`, `matplotlib`, `requests`.
- `torch.utils.data.Dataset` and `DataLoader` (`batch_size=6`, `shuffle=True`, `generator` seed `42`, `drop_last=False`) on 20 synthetic samples (`(20, 18)` `float32`, `(20,)` `int64`):
  - Output: `4` batches: 3 batches of `((6, 18), torch.float32, (6,), torch.int64)` and 1 partial batch `((2, 18), torch.float32, (2,), torch.int64)`.

---

## 4. Reproduction Commands

```powershell
# Create venv (Python 3.10.11)
& "D:\Program Files\Python\Python310\python.exe" -m venv D:\SGOD\SGOD-B2\.venv-w05

# Install B2 constraints + remaining requirements.txt + CPU PyTorch
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -m pip install -r D:\SGOD\SGOD-Group6-IDS\requirements_w02_b2.txt "pyyaml>=6.0" "matplotlib>=3.5.0" "requests>=2.28.0"
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -m pip install "torch>=2.0,<2.7" --index-url https://download.pytorch.org/whl/cpu -c D:\SGOD\SGOD-Group6-IDS\requirements_w02_b2.txt

# Verify consistency
D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -m pip check
```
