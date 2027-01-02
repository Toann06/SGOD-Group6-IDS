# SGOD-P3-W10-A2 — Multi-Round Noisy & Poisoned FL Stress Testing (`REQ-09`)

- **Task ID:** `SGOD-P3-W10-A2` (*Kiểm thử ảnh hưởng cập nhật nhiễu/đầu độc lên mô hình IDS*)
- **Owner:** `A2` — Trương Trọng Tấn (`@trongtan0079`)
- **Proposed Reviewer:** `A3` — Nguyễn Thị Trúc Ngân (`@trucngan1612`)
- **Module Version:** `1.0.0`
- **Upstream Base:** `main` (`65a709ec` — all W09 PRs merged, including `blockchain_simulator_v1`)

## 1. Scope & Upgrades Over W09-A2

`SGOD-P3-W10-A2` upgrades the single-round offline audit in `W09-A2` to a reproducible **multi-round (`R = 3` rounds, `K = 5` disjoint clients)** noisy and Byzantine poisoning stress harness over real frozen GĐ2 checkpoints and real HCRL 100k C1 purged temporal splits (`Train = 70,923`; `Val = 12,011`; locked `Test = 15,002`):

1. **5-Class Stratified Validation-Only Probe (`stratified_5class_val`):** Closes W09's `P1-05` / `W09-PEND-02` blind spot (`0 Gear`, `0 RPM` in the 2,000-sample prefix slice) by sampling all 5 classes (`Normal=1,172`, `DoS=205`, `Fuzzy=189`, `Gear=218`, `RPM=216`) strictly from `val/`. Split disjointness (`Train ∩ Val = Train ∩ Test = Val ∩ Test = ∅` by canonical `(source_file, source_line)` IDs), 5-class coverage in `stratified_5class_val`, **mandatory canonical `probe_record_ids`/`test_record_ids` provenance verification by default (`require_probe_provenance_ids=True`, 0-overlap tolerance)**, plus memory-alias and order-invariant row-fingerprint guards against forged-ID Test copies are enforced fail-closed at both CLI and runner API levels.
2. **Enforced Execution on `blockchain_simulator_v1`:** Uses `blockchain.simulator.PermissionedHashLedger` from `main` via the hardened W09-A2 `FLIntegrityGate` (9-field package-metadata binding + `metadata_hash` check), failing closed if `blockchain_simulator_v1` is unavailable. *Note: `blockchain_simulator_v1` is an in-memory simulation, NOT a deployed Hyperledger Fabric production network.*
3. **4 Head-to-Head Defense Policies Across IID & Label-Skewed Non-IID:**
   - `no_verify_fedavg` — control without Layer 1 verification.
   - `l1_only_fedavg` — Layer 1 hash/ledger only (proves L1 blocks transit tampering but CANNOT stop malicious-but-valid model poisoning).
   - `l1_l2_l3_quarantine_fedavg` — Layer 1 + W08-A2 Layer 2/3 behavioral quarantine + FedAvg.
   - `l1_coord_trimmed_mean` — Layer 1 + Byzantine-tolerant coordinate-wise Trimmed Mean (`trim_k = 1`, PyTorch lower-median fallback when `n <= 2*trim_k`).
   - *Non-IID scope note:* The 10 Non-IID runs cover **both clean baseline stability/FRR** (`clean_non_iid_l123`, `clean_non_iid_trimmed`) **and valid-hash Sign-Flip `1/5` poisoning** (`poison_sign_flip_1of5_non_iid_{l1,l123,trimmed}`) across both models. Client partitions (`5 × 512 = 2,560`) are strictly disjoint **within each distribution independently** (`IID` and `Non-IID` are separate experiments sharing `87` Train IDs ≈ `3.40%`).
4. **50 Controlled Multi-Round Runs (`150` FL rounds, `750` client submissions):** 25 scenarios × 2 frozen models (`W05 MLP 23f v1.0.0`, `T = 1.0`; `W06 1D-CNN 23f v2.0.0`, `T = 0.4`), including a direct ablation between `stratified_5class_val` and `legacy_w09_prefix_val` under norm-bounded stealth Gear/RPM poisoning. Nominal hyperparameters (`R = 3`, `K = 5`, base `seed = 42`) align with `W10-B1` (`K = 5, seed = 42`, W06 snapshot scope) and `W10-B2` (`R = 3, K = 5, seed = 42`, synthetic offline scope), while each module executes its own independent experiment scope.

## 2. Package Layout

```text
src/w10_a2/
├── __init__.py
└── poisoning_stress_runner.py
scripts/w10_a2/
├── __init__.py
└── run_w10_a2_poisoning_stress.py
tests/w10_a2/
├── __init__.py
└── test_w10_a2_poisoning_stress.py
results/w10_a2/
├── w10_a2_multiround_matrix.csv
├── w10_a2_per_round_trajectory.csv
├── w10_a2_stress_summary.json
├── w10_a2_probe_stratification.json
└── SHA256SUMS.txt
docs/w10_a2/
└── README.md
reports/a2/week10/
└── A2_W10_Noise_and_Poisoning_Stress_Report.md
```

## 3. Reproducibility & Verification Commands

Run directly from repository root (no `PYTHONPATH` required).

> **Windows line-ending note:** All deliverables are committed with strict LF (`\n`) and verified by `SHA256SUMS.txt` in `tests/w10_a2/test_w10_a2_poisoning_stress.py`. On Windows, clone or checkout with `core.autocrlf=false` (e.g., `git clone -c core.autocrlf=false ...` or `git config core.autocrlf false && git checkout -- .`) so Git does not rewrite LF into CRLF during checkout.

```bash
# 1. Run unit, E2E, fault-injection, and exported-artifact verification tests
python -m pytest -v tests/w10_a2/test_w10_a2_poisoning_stress.py

# 2. Re-run full 50-scenario (150-round) real HCRL 100k stress audit
#    Note: official matrix requires --num-clients 5 to match 1of5/2of5 scenario & KPI schema
python scripts/w10_a2/run_w10_a2_poisoning_stress.py <PATH_TO_HCRL_100K_EXPORT_DIR> \
  --out-dir results/w10_a2 \
  --num-rounds 3 --num-clients 5 --samples-per-client 512 \
  --probe-size 2000 --min-per-class 150 --trim-k 1 --seed 42
```

## 4. Downstream Handoff Schema (W10-A3 / W10-A4 / W10-A1)

- **`results/w10_a2/w10_a2_multiround_matrix.csv` (50 rows):** Scenario-level initial/final/delta metrics (`accuracy`, `macro_f1`, `benign_fpr`, `delta_fnr_{dos,fuzzy,gear,rpm}`), `benign_frr`, `malicious_mitigation_rate`, `triggered_rules`, and `init/final_global_hash` for `W10-A3` (Ngân) before/after tables and plots.
- **`results/w10_a2/w10_a2_per_round_trajectory.csv` (150 rows):** Round-by-round (`round_id = 1..3`) progression showing multi-round compounding degradation under `l1_only_fedavg` (both IID and Non-IID) vs stability under `l1_l2_l3_quarantine_fedavg` and breakdown of `l1_coord_trimmed_mean` at `2/5` (`40%`) malicious Sign-Flip clients.
- **`results/w10_a2/w10_a2_probe_stratification.json`:** Verifiable class distribution and index SHA-256 hashes comparing `stratified_5class_val` against `legacy_w09_prefix_val`.
- **`results/w10_a2/w10_a2_stress_summary.json`:** Complete configuration, frozen checkpoint hashes, IID/Non-IID partition manifests, KPI summary, and per-round telemetry for `W10-A4` (Nhi) and `W10-A1` (Việt).

## 5. Security & Governance Boundaries

- **Hash Integrity != Benign Weights:** Layer 1 hash/ledger verification (`blockchain_simulator_v1`) detects `6/6` transit exponent bit-flips, but blocks `0/12` IID Sign-Flip/Scaling updates, `0/6` Non-IID Sign-Flip updates, and `0/6` targeted Gear/RPM updates.
- **Thresholds Status:** All L2/L3 quarantine thresholds (`max_relative_l2=0.25`, `min_cosine_similarity=0.85`, `max_layer_rel_l2=0.50`, `max_flip_rate=0.02`, `max_macro_f1_drop=0.02`, `max_js_divergence=0.02`) remain **`PENDING_MENTOR`**.
- **Scope Disclaimer:** Local CPU simulation (`5 × 512` Train samples per distribution, 3 rounds; Non-IID tested on clean baselines + `1/5` Sign-Flip poisoning) tests integrity/poisoning defense mechanics and does not claim production Hyperledger Fabric throughput or full-scale FL convergence.
