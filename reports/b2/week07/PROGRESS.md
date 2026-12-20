# W07-B2 Progress & Session Summary

- **Task:** SGOD-P2-W07-B2 (`REQ-05`)
- **Branch:** `feature/P2-W7-B2-reproducibility-validation` (pushed commit `fd28108`, có bổ sung `preliminary_upstream_reproducibility.json` chưa commit)
- **Status:** Đã bổ sung `verify_preliminary_upstream_artifacts()` kiểm chứng các artifact sơ bộ từ C3 (`3f8c6a7`), C4 (`6be8912`), B1 W06 scaled (`c275129`, 12 runs 4 kịch bản × 3 seeds) và A2 W06 (`9ebb5df`, `cnn1d`/`lstm` 22f/23f). Tất cả được gắn nhãn **`PRELIMINARY_NOT_GD2_ACCEPTANCE`**.

## Verified Results
- `test_w07_reproducibility.py`: **5 passed**
- Combined B2 regression: **265 passed**
- `dataset_partition_reproducibility.json`: `PASS`
- `a2_a3_multiseed_reproducibility.json`: `PASS` (`compared_seed_runs=6`, `max_a2_a3_macro_f1_diff=0.0`)
- `preliminary_upstream_reproducibility.json`: `PASS` (`PRELIMINARY_NOT_GD2_ACCEPTANCE`)
