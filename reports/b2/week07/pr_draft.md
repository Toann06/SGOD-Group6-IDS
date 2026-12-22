# PR Draft — SGOD-P2-W07-B2 (REQ-05)

**Title:** `feat(B2): W07 dataset, checkpoint, multi-seed, and FL-log reproducibility validator (SGOD-P2-W07-B2)`
**Target branch:** `main` <- `feature/P2-W7-B2-reproducibility-validation`
**Task / Owner:** `SGOD-P2-W07-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `27/12/2026`
**PR State:** **Draft** (chờ official W06 FL logs `24/12` và GD2 feature freeze `25/12`).

## Summary
- Thêm `src/federated/w07_reproducibility.py`: kiểm chứng `dataset_identity_hash`, `split_manifest`, 3 kịch bản core W05, đối chiếu báo cáo A2/A3 3-seed (`max_diff=0.0`), `compare_fl_round_logs()`, `verify_preliminary_upstream_artifacts()`, và `verify_w07_release_candidates()` (đối chiếu `w07_b1/partition_manifest.json` `w07-1.0.0-rc1`, `w07_a2_demo_release_manifest.json`, và `w06_a3/model_comparison_report.json` `6+12=18` runs).
- Phân biệt rõ release candidate (`NOT FROZEN`) vs frozen release, report reconciliation vs independent rerun, same-seed determinism vs cross-seed variation (`42/43/44`), và **`PRELIMINARY_NOT_GD2_ACCEPTANCE`**.

## Verification
- `tests/federated/test_w07_reproducibility.py` (`.venv-w06-py311`): **6 passed**.
- `tests/federated tests/preprocessing tests/unit/data_validation -q` (`.venv-w06-py311`): **266 passed**.
- `results/federated/week07/release_candidate_reproducibility.json`: `PASS` (`PRELIMINARY_NOT_GD2_ACCEPTANCE`).
