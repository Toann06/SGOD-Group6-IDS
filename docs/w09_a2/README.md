# SGOD-P3-W09-A2 — Intact vs Tampered FL Round Integrity Audit (`v1.0.0`)

- **Task / Requirement:** `SGOD-P3-W09-A2` (`REQ-09`)
- **Owner:** Trương Trọng Tấn (`A2`)
- **Proposed Reviewer:** Nguyễn Thị Trúc Ngân (`A3`)
- **Target Branch:** `feature/P3-W09-A2-tampered-fl-run` (branched cleanly from `origin/main` `ff9be2b`)

## 1. Purpose & Security Boundary

Runs an offline, deterministic FL round audit over two real frozen GĐ2 models (**W06 1D-CNN 23f `v2.0.0`** primary Demo model and **W05 MLP 23f `v1.0.0`** fallback baseline) reusing C2 `UpdateValidator` & `fedavg()`, C3 binary serialization (`sgod-torch-bin-v1`), and a contract-v2 hash ledger gate across **14 FL round scenarios** (= **28 real runs**, **92 verification events**).

- **Data split separation:** Honest client local updates are trained on disjoint slices of real HCRL 100k `train/` (`3 × 512` samples); Layer 3 behavioral screening uses **Validation-only** (`2,000` of `12,011` `val/` samples — composition: `1,319` Normal, `644` DoS, `37` Fuzzy, `0` Gear, `0` RPM); all reported Before/After IDS metrics are evaluated on the **locked `15,002`-sample HCRL `test/` split**.
- **Ledger backend transparency:** Automatically attaches to `blockchain.simulator.PermissionedHashLedger` (PR `#76`) when present on `main`, and falls back to the explicitly marked in-memory contract-v2 mock (`ledger_backend="marked_local_mock_v2"`) when run standalone on `main` (`ff9be2b`).
- **Critical security boundary (ClickUp DoD #4):** Within the 28 tested runs, Layer 1 hash & ledger verification blocked all tested transit tampering (`8/8`) and replay/metadata tampering (`12/12`) with `0/12` benign false rejections, **but does NOT prove weights are benign**. All `4/4` valid-hash poisoning updates bypassed Layer 1 and required Layer 2/Layer 3 behavioral screening (`4/4` quarantined).

## 2. Reproducible Commands (from Repository Root)

```powershell
# 1. Run unit, ledger contract, 3-mode verification, hardening, and artifact integrity tests
python -m pytest -v tests/w09_a2/test_w09_a2_fl_integrity_runner.py

# 2. Check Ruff (Python 3.10 target)
ruff check --isolated --target-version py310 src/w09_a2 scripts/w09_a2 tests/w09_a2

# 3. Re-run the full 28-scenario audit on local HCRL 100k C1 export (no PYTHONPATH needed)
python scripts/w09_a2/run_w09_a2_fl_integrity_audit.py <path_to_HCRL_c1_c2_export_100k> --samples-per-client 512 --probe-slice-size 2000 --seed 42
```

## 3. Output Artifacts & Schema Handover (for `W09-A3` / `W09-A4` / `W09-A1`)

| File | Purpose |
|---|---|
| `results/w09_a2/w09_a2_fl_integrity_matrix.csv` | 28 rows (`14` scenarios × `2` models) with `before_*`/`after_*`/`delta_*` Accuracy, Macro-F1, and Benign FPR, per-class FNR deltas (`delta_fnr_dos`, `delta_fnr_fuzzy`, `delta_fnr_gear`, `delta_fnr_rpm`), accepted/rejected/quarantined counts, and pipe-delimited `reject_codes`. Primary tabular input for **`W09-A3`**. |
| `results/w09_a2/w09_a2_fl_integrity_summary.json` | Complete structured summary, checkpoint metadata, KPI summary, and full per-run details (including `before`/`after` per-class FNR; zero personal paths). |
| `results/w09_a2/w09_a2_verify_audit_log.jsonl` | 92 structured per-submission verification events (`accepted`, `status_code`, `rejection_layer`, `ledger_tx_id`, `triggered_rules`). |
| `results/w09_a2/SHA256SUMS.txt` | Verified SHA-256 manifest covering all 11 deliverable files (LF, UTF-8 without BOM). |
| `reports/a2/week09/A2_W09_Intact_vs_Tampered_FL_Report.md` | Full technical report with before/after quantitative comparison tables, probe split disclosure, and security boundary analysis. |
