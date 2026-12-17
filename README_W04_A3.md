# SGOD-P2-W04-A3 — Locked Experiment Config (`v1.0-locked`), Metrics Logger & `CFG-0 vs CFG-A` Evaluator

- **Task ID:** `SGOD-P2-W04-A3` (Phase 2 — Week 4, deadline `12/12/2026`)
- **Owner:** **A3 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, Group 6, UTH — `SGOD FL-BC-IDS`)
- **Merged PR:** `#22` (`feature/P2-W04-A3-eval-integration`)
- **Upstream Inputs:** `A3 V1.1` (`PR #17`, `41/41` passed), `A1 model_interface.md v1.0.2`, `A2` (`commit 4050e6a`, `real_hcrl_100k_test_predictions.npz`)
- **Status:** **47/47 unit & integration tests PASSED** (`41/41` W03-A3 + `6/6` W04-A3), `pyrefly 0 errors`, `ruff All checks passed`, `config_sha256` & `SHA256SUMS.txt` **100% verified**.

## 1. Directory Structure (Collision-Free for `SGOD-Group6-IDS`)

```text
P2-W4-A3/
├── configs/w04_a3/experiment_config.json         # v1.0-locked (global_iat aligned, origin_real_unlocked=True)
├── training/w04_a3/locked_config_loader.py       # Strict validator for v1.0-locked config
├── training/w04_a3/eval_cfg0_vs_cfga.py          # Phase2Evaluator bridge for real CFG-0 & FL CFG-A
├── tests/w04_a3/test_w04_a3_cfg0_vs_cfga.py      # 6 integration & guard tests
├── docs/w04_a3/baseline_comparison_spec.md       # CMP-01..CMP-04 comparison spec
├── reports/a3/week04/Bao_cao_SGOD_P2_W04_A3.md   # Technical report synced with verified outputs
├── results/w04_a3/                               # Real CFG-0 & CFG-0 vs CFG-A JSON/CSV, test_results.txt, SHA256SUMS.txt
└── README_W04_A3.md
```

## 2. Quickstart (Reproducible Verification)

```powershell
# Run W04-A3 tests
python -B -m unittest discover -s tests/w04_a3 -v

# Re-run CFG-0 real evaluation + CFG-0 vs CFG-A comparison bundle
python training/w04_a3/eval_cfg0_vs_cfga.py `
  --config configs/w04_a3/experiment_config.json `
  --cfg0-npz results/w04_a2/real_hcrl_100k_test_predictions.npz `
  --cfg0-meta checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.meta.json `
  --cfg0-summary results/w04_a2/real_hcrl_100k_train_summary.json `
  --output-dir results/w04_a3
```
