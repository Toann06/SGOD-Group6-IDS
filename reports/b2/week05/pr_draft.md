# PR Draft — SGOD-P2-W05-B2

**Title:** `feat(B2): implement client materializer, label alignment, and local PyTorch DataLoader (SGOD-P2-W05-B2)`
**Base:** `main` (`e798359`) ← **Compare:** `feature/P2-W5-B2-local-dataloader`
**Owner:** Huỳnh Nhật Huy (B2) | **Reviewer:** B1 | **REQ:** REQ-05

## Summary
- Implemented memory-bounded streaming client partition materializer (`src/federated/client_materializer.py`) mapping B1 `0-based` packed `int64` keys to `hcrl_frame_18` (`float32 (N_k, 18)`) and `int64` labels via `open_memmap` without full-dataset RAM load.
- Implemented strict row-for-row label alignment verifier (`src/federated/label_alignment.py`, `LA01`–`LA07`) against `index.npz` and `partition_map.json`, preserving global `num_classes=5` on missing-class Non-IID clients.
- Implemented memory-mapped PyTorch `LocalClientDataset` & `create_client_dataloader` (`src/federated/local_dataloader.py`) supporting `multiclass` (`C=5`) and `binary` (`C=2`) without duplicating `X.npy`, with deterministic seeded shuffling and exact `n_k` sample accounting.

## Verification
- `pytest -p no:cacheprovider tests/federated tests/preprocessing tests/unit/data_validation -q` → **260 passed, 0 failed, 0 skipped** (`14.94s`).
- Full-scale real-data validation across all 3 delivered B1 core scenarios (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`): **15/15 clients PASS**, `9,777,415` rows/scenario, **0** label mismatches, **0** duplicates/overlap/leakage.
- Independent B1 materialized artifact compatibility audit (`reports/b2/week05/b1_artifact_compatibility_audit.md`): **100%** row-for-row `X.npy`/`y.npy`/`metadata.csv` (`1-based` ↔ `0-based`) equivalence across `15/15` clients + `B1_val_test.zip` (`0` leakage); `CANFrameDataset` smoke tests **5/5 PASS**.

## Limitations & Pending Dependencies
- Remaining 5 B1 Dirichlet scenarios (`NOT_VERIFIABLE` locally).
- Upstream `datetime.UTC` in A2/A3 (`Python >= 3.11`) vs B2 `.venv-w05` (`Python 3.10.11`).
- Pending `17/12` A→B checkpoint/API, `19/12` B+C FL round (`flwr`), and `DEC-002..009`, `D-02`, `D-05`.
