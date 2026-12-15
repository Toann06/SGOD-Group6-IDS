# SGOD-P2-W05-A3 — Metrics v1, `Phase2Evaluator` & CAN-ID Ablation (`v1.0`)

- **Task ID:** `SGOD-P2-W05-A3` (`REQ-04`)
- **Owner:** **A3 — Trúc Ngân** · **Reviewer:** `A2`
- **Status:** **`COMPLETE`** (`7/7` real `observed` runs evaluated: `W04-A2 18f` + `6/6` `W05-A2 23f/22f` × 3 seeds; `0` inferred; `0` PyTorch dependency).

## 1. Directory Layout (C4-Compliant, 0 Root Clutter)
- `src/w05_a3/` — `metrics.py`, `confusion_matrix.py`, `phase2_evaluator.py`, `can_id_ablation.py`
- `scripts/w05_a3/run_w05_a3_evaluation.py` — Reproducible CLI pipeline
- `tests/w05_a3/test_w05_a3_suite.py` — Automated unit & integration tests
- `results/w05_a3/` — `metrics_v1.{csv,json}`, `three_seed_summary.{csv,json}`, `ablation_23f_vs_22f.{csv,json}`, `confusion_matrix/`, `figures/` (6 PNGs), `SHA256SUMS.txt`
- `reports/a3/week05/` — `METRICS_V1.md`, `ABLATION_23F_VS_22F.md`

## 2. Quickstart (Requires `numpy`, `scikit-learn`, `matplotlib`, `pytest`; no `torch`)
```powershell
# Run all automated tests
python -B -m pytest tests/w05_a3 -p no:cacheprovider -v

# Re-run full evaluation against W04-A2 and W05-A2 artifacts
python -B scripts/w05_a3/run_w05_a3_evaluation.py --w04-a2-root . --w05-a2-root . --out-dir results/w05_a3
```
