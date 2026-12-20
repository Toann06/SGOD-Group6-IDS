# PR Draft — SGOD-P2-W07-B2 (REQ-05)

**Title:** `feat(B2): W07 dataset, checkpoint, multi-seed, and FL-log reproducibility validator (SGOD-P2-W07-B2)`
**Target branch:** `main` <- `feature/P2-W7-B2-reproducibility-validation`
**Task / Owner:** `SGOD-P2-W07-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `27/12/2026`
**PR State:** **Draft** (chờ official W06 FL logs `24/12` và GD2 feature freeze `25/12`).

## Summary
- Thêm `src/federated/w07_reproducibility.py`: kiểm chứng `dataset_identity_hash`, `split_manifest`, 3 kịch bản core W05, đối chiếu A2/A3 3-seed (`max_diff=0.0`), `compare_fl_round_logs()`, và `verify_preliminary_upstream_artifacts()` kiểm chứng các artifact sơ bộ từ C3 (`3f8c6a7`), C4 (`6be8912`), B1 W06 scaled (`c275129`) và A2 W06 (`9ebb5df`).
- Phân biệt rõ report reconciliation, fixture-based tests, same-seed determinism (2 tiến trình độc lập), cross-seed variation (`42/43/44`), và **`PRELIMINARY_NOT_GD2_ACCEPTANCE`** với official GD2 acceptance.

## Verification
- `tests/federated/test_w07_reproducibility.py`: **5 passed** (trên cả Python `3.10.11` và `3.11.9`).
- `tests/federated tests/preprocessing tests/unit/data_validation -q` (Python `3.10.11`): **265 passed**.
