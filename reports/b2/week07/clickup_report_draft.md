# ClickUp Report Draft — SGOD-P2-W07-B2 (REQ-05)

- **Trạng thái:** Ready for Review (`PR #71` Open, `391bf71`) — Release Candidate Verified (`PRELIMINARY_NOT_GD2_ACCEPTANCE`)
- **Branch:** `feature/P2-W7-B2-reproducibility-validation`
- **Đã hoàn thành:**
  1. Xác thực dataset identity hash, split manifest reproducibility, 3 kịch bản core W05, và đối chiếu A2/A3 3-seed (`max_diff = 0.0` trên 6 cặp).
  2. Đối chiếu release candidates W07-B1 (`w07-1.0.0-rc1`), W07-A2 (`cnn1d_23f`, `cnn1d_22f`, `mlp_23f`) và W06-A3 (`18` runs) -> `PASS` (`PRELIMINARY_NOT_GD2_ACCEPTANCE`).
  3. Kiểm thử `test_w07_reproducibility.py` (`.venv-w06-py311`, 26/12): **6 passed in 11.57s**; combined B2 regression: **266 passed**.
  4. Đối chiếu `origin/main` (`4311ae5` đã merge W07-A1/A2/A3/A4/B3/C2) và xác nhận W06-B2 đã hoàn tất 9/9 lượt chạy full-scale Option 4, gỡ nút thắt số liệu FL full-scale cho W07-A3.
- **Chờ mốc ngoài:** Mentor/Leader chốt GD2 freeze chính thức (`W07-A2` hiện vẫn `DEMO_RELEASE_CANDIDATE_PENDING_MENTOR`) và review/merge PR `#71` trước `27/12`.
