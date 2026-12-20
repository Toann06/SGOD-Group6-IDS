# PR Draft — SGOD-P2-W07-B2 (REQ-05)

**Title:** `feat(B2): W07 dataset, checkpoint, multi-seed, and FL-log reproducibility validator (SGOD-P2-W07-B2)`
**Target branch:** `main` <- `feature/P2-W7-B2-reproducibility-validation`
**Task / Owner:** `SGOD-P2-W07-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `27/12/2026`
**PR State:** **Draft** (không chuyển Ready for review trước khi có official W06 FL logs `24/12` và GD2 feature freeze `25/12`).

## Summary
- Thêm `src/federated/w07_reproducibility.py`: kiểm chứng `dataset_identity_hash`, `split_manifest` reproducibility, 3 kịch bản core W05, đối chiếu báo cáo A2/A3 3-seed (`42, 43, 44`), và `compare_fl_round_logs()` cho same-seed vs cross-seed.
- Thêm `tests/federated/test_w07_reproducibility.py`: bao gồm fixture-based tests (missing-input, loss drift boundary) và kiểm tra deterministic forward/backward trên **2 tiến trình Python độc lập**.
- **Phân biệt rõ:** đối chiếu báo cáo (`report reconciliation`, `max_diff=0.0` trên 6 cặp A2/A3), fixture tests, kiểm tra same-seed độc lập, và bằng chứng nghiệm thu GD2 chính thức (chưa có).

## Verification & Upstream State
- **Tested base:** `d7d2acf` (trước khi `origin/main` tiến lên `9eef8ec` với PR #41, #44, #45, #46; chưa chạy lại regression trên `9eef8ec`).
- `tests/federated/test_w07_reproducibility.py`: **4 passed**
- `tests/federated tests/preprocessing tests/unit/data_validation -q`: **264 passed**
- **Reproduce:** `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/federated/test_w07_reproducibility.py -q`

## Remaining Blockers & Final Acceptance Limitations
- Log multi-round W05 của C3/C4 hiện chỉ nằm ở nhánh remote chưa merge (`P2-W05-C3-multiround-audit`, `P2-W5-C4-fl-integration-smoke`).
- Chưa thể nghiệm thu cuối GD2 trước khi có official W06 FL logs (`24/12`) và frozen checkpoints (`25/12`).
