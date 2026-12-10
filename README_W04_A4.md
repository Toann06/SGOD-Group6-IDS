# SGOD-P2-W04-A4 — Edge-Input Guardrails & Prototype MLP Reliability Audit (`v1.0`)

- **Task ID:** `SGOD-P2-W04-A4` (Phase 2 — Week 4, deadline `13/12/2026`)
- **Owner:** **A4 — Nguyễn Quốc Việt** (Group 6, UTH — `SGOD FL-BC-IDS`)
- **Audited Target:** `SGOD-P2-W04-A2` (`commit 4050e6a`, `mlp_hcrl_frame_18_real_100k.pt`, `real_hcrl_100k_test_predictions.npz`)
- **Status:** **`30/30` unit tests PASSED** · `pyrefly 0 errors` · `ruff All checks passed` · `0` conflicts with `origin/main` · `SHA256SUMS.txt` verified.

## 1. Directory Structure (Collision-Free for `SGOD-Group6-IDS`)

```text
SGOD-Group6-IDS/
├── src/w04_a4/audit.py                          # validate(), predict_checked(), reliability() (incl. DLC<->mask guard)
├── scripts/w04_a4/run_audit.py                  # Live audit CLI for A2 checkpoint, direct probes & reliability metrics
├── tests/w04_a4/test_w04_a4_audit.py            # 30 automated edge & reliability tests
├── results/w04_a4/                              # audit.json, audit_log.txt, test_results.txt, SHA256SUMS.txt
├── reports/a4/week04/Bao_cao_SGOD_P2_W04_A4.md  # Anomaly & prediction reliability report (v1.0)
└── README_W04_A4.md
```

## 2. Quickstart (Reproducible Verification)

```powershell
# Run all 30 automated edge & reliability tests
python -B -m unittest discover -s tests/w04_a4 -v

# Run live audit against A2 real checkpoint & predictions (from repo root or SGOD-Group6-IDS/)
python scripts/w04_a4/run_audit.py <path_to_SGOD_P2_W04_A2_or_repo_root>
```

## 3. Honest Scope Notes
- No model training performed by A4; A4 guard layer is independent of A2 model internals.
- `raw_11bit` bounds apply to 11-bit HCRL frames (`can_id_int <= 2047`, `dlc <= 8`, `data_i <= 255`); `fixed_scaled` assumes `[0, 1]` protocol scaling.
- `reliability()` audits A2's supplied `real_hcrl_100k_test_predictions.npz` (`15,002` test samples) and verifies checkpoint SHA-256 (`weights_only=True`, `require_frozen=True`).
