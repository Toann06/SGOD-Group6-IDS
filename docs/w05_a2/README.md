# SGOD-P2-W05-A2 — Real HCRL 3-Seed `MLPBaseline` (`Baseline-A 23f` vs `Baseline-B 22f`)

- **Task ID:** `SGOD-P2-W05-A2` (Phase 2 — Week 5, handover gate `17/12/2026`)
- **Owner:** **A2 — Trương Trọng Tấn** (Group 6, UTH — `SGOD FL-BC-IDS`)
- **Python Compatibility:** `Python >= 3.10` (`timezone.utc`, verified on Python `3.13.5`)
- **QA Gates:** `pyrefly 0 errors` · `ruff All checks passed` · `10/10 pytest PASSED` · `C3 sgod-torch-bin-v1` round-trip PASS · `0` Git conflicts.

## 1. Key Deliverables
- `models/w05_a2/feature_profiles.py` — Canonical `b2_baseline_a_23` (`23f`) & `b2_baseline_b_22` (`22f`) causal temporal feature builder (resets at every `source_file` boundary) + train-only `StandardScaler`.
- `models/w05_a2/mlp_model.py` — Python `3.10+` parameterized `MLPBaseline`, `save_checkpoint()`, and 6-step `verify_checkpoint(weights_only=True)`.
- `training/w05_a2/train_w05_a2_ablation.py` — Deterministic 3-seed (`[42, 43, 44]`) × 2-profile (`23f`, `22f`) real HCRL trainer (`max val Macro-F1`, tie-break `min val_loss`, `checkpoint_frozen=True`).
- `checkpoints/w05_a2/mlp_b2_baseline_{a_23,b_22}_best.{pt,meta.json}` — Frozen best checkpoints for `B3`, `A3`, `A4`, `C2`, `C3`.
- `results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz`, `w05_a2_3seeds_summary.json`, `w05_a2_ablation_summary.csv`, `SHA256SUMS.txt`.
- `reports/a2/week05/Bao_cao_SGOD_P2_W05_A2.md`.

## 2. Quickstart
```powershell
# Run unit & determinism tests
python -B -m pytest tests/w05_a2 -p no:cacheprovider -v

# Re-run full 6-run (23f & 22f x 3 seeds) training on external C1 HCRL export
python -B training/w05_a2/train_w05_a2_ablation.py <path_to_HCRL_c1_c2_export_100k> --epochs 5
```
