# SGOD-P2-W04-A2 — Parameterized PyTorch MLP Baseline & Real HCRL Verification (Phase 2, Week 4)

- **Task ID:** `SGOD-P2-W04-A2`
- **Owner:** **A2 — Trương Trọng Tấn** (Group 6, UTH — `SGOD FL-BC-IDS`)
- **Contract Alignment:** **100% aligned with A1 `model_interface.md` & `fl_contract.md` (`v1.0.2-draft-aligned`)**
- **Verification Status (`08/12/2026`):**
  - `pyrefly check`: **`0 errors`** · `ruff check`: **`All checks passed!`** · `pytest`: **`25/25 PASSED`**
  - `A2 Sanity Check` (`src/a2_input_spec/`): **`PASS = 99 | FAIL = 0 | SKIP = 0`** (closed both Week 3 `SKIP` items using official HCRL raw files + `C1 w3_c1.py` continuous `100,000`-row export verified by `C2 W3Dataset`)
  - `MLPBaseline` Real HCRL `100k` continuous slice (`hcrl_frame_18`, `5` classes, `3` epochs, `seed=42`, `training_origin="REAL"`): **Test Accuracy `99.41%` · Macro-F1 `0.9730` · Weighted-F1 `0.9942` · Benign FPR `0.0066`** *(honest scope note: trained on first `20,000` consecutive physical lines per official HCRL source file = `100,000` rows; ready to re-run on full `13.99M`-row C1/C2 release with a single `--c1-c2-dir` command).*

## 1. Directory Structure (Collision-Free for `SGOD-Group6-IDS`)

```text
SGOD_P2_W04_A2/
├── configs/w04_a2/mlp_baseline_config.json              # Parameterized profiles (18/23/22/10, global_iat) & labels (5/2/6)
├── models/w04_a2/mlp_baseline.py                        # MLPBaseline (backbone.*/classifier.*), model_signature, 6-step verify_checkpoint
├── training/w04_a2/train_mlp_baseline.py                # Deterministic trainer + NPZ / C1-C2 run_dir / synthetic loader
├── tests/w04_a2/test_mlp_baseline.py                    # Pytest suite (25 tests: shapes, guards, Flower hooks, C1/C2 integration)
├── docs/w04_a2/model_interface_draft.md                 # Alignment record referencing canonical A1 model_interface.md v1.0.2
├── checkpoints/w04_a2/                                  # Pure state_dict .pt + .meta.json (2 smoke + 1 real HCRL 100k)
├── results/w04_a2/                                      # Smoke & real HCRL summaries, pytest log, and 99/0/0 sanity check evidence
├── README.md
└── SHA256SUMS.txt
```

## 2. Quickstart (Reproducible Verification)

```powershell
# Run type check, lint, and full pytest suite
..\.venv_sgod_p2\Scripts\pyrefly.exe check --python-interpreter-path ..\.venv_sgod_p2\Scripts\python.exe --search-path . .
..\.venv_sgod_p2\Scripts\ruff.exe check .
..\.venv_sgod_p2\Scripts\python.exe -m pytest tests\w04_a2 -v

# Train MLPBaseline on a C1/C2 W3 export directory ({train,val,test}/{X.npy,y.npy,report.json})
..\.venv_sgod_p2\Scripts\python.exe training\w04_a2\train_mlp_baseline.py `
  --profile hcrl_frame_18 --label-contract hcrl_multiclass_5 --c1-c2-dir <c1_c2_export_dir> `
  --epochs 3 --batch-size 256 --seed 42 --real-data `
  --checkpoint-out checkpoints\w04_a2\mlp_hcrl_frame_18_real_100k.pt `
  --metadata-out checkpoints\w04_a2\mlp_hcrl_frame_18_real_100k.meta.json `
  --summary-out results\w04_a2\real_hcrl_100k_train_summary.json
```
