# ClickUp Report Draft — SGOD-P2-W07-B2 (REQ-05)

- **Trạng thái:** Implementation Ready / Release Candidate Verified (`PRELIMINARY_NOT_GD2_ACCEPTANCE`)
- **Branch:** `feature/P2-W7-B2-reproducibility-validation`
- **Đã hoàn thành:**
  1. Xác thực dataset identity hash, split manifest reproducibility, 3 kịch bản core W05, và đối chiếu A2/A3 3-seed (`max_diff = 0.0` trên 6 cặp).
  2. Đối chiếu release candidates W07-B1 (`w07-1.0.0-rc1`), W07-A2 (`cnn1d_23f`, `cnn1d_22f`, `mlp_23f`) và W06-A3 (`18` runs) -> `PASS` (`PRELIMINARY_NOT_GD2_ACCEPTANCE`).
  3. Kiểm thử `test_w07_reproducibility.py` (`.venv-w06-py311`): **6 passed**; combined B2 regression: **266 passed**.
- **Chờ mốc ngoài:** Official W06 FL logs (`24/12`) và GD2 frozen checkpoints (`25/12`) trước deadline `27/12`.
