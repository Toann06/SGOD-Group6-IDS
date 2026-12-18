# Integration Handoff — SGOD-P2-W05-B2

**From:** B2 (Huỳnh Nhật Huy) | **To:** B1 (Reviewer), B3 (FL Client), C2 (FL Server), A2/A3
**Date:** 2026-12-11 | **Status:** `READY_FOR_REVIEW`

---

## 1. Deliverables for B1 / B3 / C2

- **Modules:** `src/federated/client_materializer.py`, `src/federated/label_alignment.py`, `src/federated/local_dataloader.py`.
- **Full Materialized Core-3 Shards (Local External Storage):** `D:\SGOD\SGOD-B2\outputs\week05\full\{iid_K5_seed42,label_K5_a0.5_nsiid_seed42,time_K5_seed42}\<client_id>\`.
- **Usage Guide:** `docs/federated/README_W05_B2.md`.
- **Contract Guarantees:** `X: torch.float32 (B, 18)` (`hcrl_frame_18`), `y: torch.int64 (B,)` (`0..4` multiclass or `0..1` binary), exact `n_k == len(dataset)`, `0` val/test leakage, `0-based` `source_line` keys in `keys.npy` (`convert_c1_line_to_b1()` provided for C1/C2 `1-based` boundary).

## 2. B1 Materialized Artifacts Compatibility & Loader Guidance (B3 / C2)

An independent audit (`reports/b2/week05/b1_artifact_compatibility_audit.md`) verified B1's materialized archives (`B1_train_iid.zip`, `train_label_a0.5_nsiid.zip`, `B1_train_time.zip`, `B1_val_test.zip`):
- **100% Equivalence:** Across all `3` core scenarios (`15/15` clients, `9,777,415` rows/scenario), B1's `X.npy`, `y.npy`, and `1-based` `metadata.csv` (`source_line - 1`) match W05-B2 shards row-for-row (`exact_row_order_match = true`, `0` feature/label mismatches, `0` val/test leakage).
- **Two Supported Paths:**
  - **B1 Materialized Layout (`client_<0..4>/train/` & `B1_val_test.zip`):** Load with **`CANFrameDataset`** (`src/dataloader.py`; `5/5` real smoke PASS, `multiclass` `C=5`).
  - **B2 Materialized Layout (`<scenario>/<client_id>/`):** Load with **`LocalClientDataset`** (`src/federated/local_dataloader.py`; supports `multiclass` `C=5` and `binary` `C=2` without `X.npy` duplication, plus SHA-256 `keys.npy`/`client_manifest.json` verification).
  - `LocalClientDataset` intentionally rejects B1's `C1`-layout folders (`FileNotFoundError` for missing `keys.npy` and `client_manifest.json`).

## 3. Pending External Integration Items

1. **Upstream Python `3.11+` `datetime.UTC` (`models/w04_a2/mlp_baseline.py:23`, `training/w04_a3/eval_cfg0_vs_cfga.py:9`):** Blocks importing `MLPBaseline` in Python `3.10.11` (`.venv-w05`). Coordinate with A2/A3/C4 before `17/12` A→B & `19/12` B+C integration.
2. **Flower (`flwr`):** Deferred until `19/12` B+C FL round.
3. **Mentor Decisions:** `DEC-002..009` (including `DEC-003` binary vs multiclass and `DEC-007` feature profile), `D-02`, `D-05`, and remaining 5 B1 scenarios (`NOT_VERIFIABLE` locally).
