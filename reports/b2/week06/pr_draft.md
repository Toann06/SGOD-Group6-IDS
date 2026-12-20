# PR Draft — SGOD-P2-W06-B2 (REQ-05)

**Title:** `feat(B2): W06 class distribution audit and IID vs Non-IID experiment preparation (SGOD-P2-W06-B2)`
**Target branch:** `main` <- `feature/P2-W6-B2-class-distribution-experiments`
**Task / Owner:** `SGOD-P2-W06-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `24/12/2026`
**PR State:** **Draft** (không chuyển Ready for review trước khi chốt `22/12` `experiment_config` và khắc phục `datetime.UTC`).

## Summary
- Thêm `src/federated/w06_class_distribution.py`: kiểm toán phân bố 5 lớp trên toàn bộ 8 kịch bản B1 (`client_summary.csv` + `expected_num_samples.json`), **tách bạch rõ** 3 kịch bản core đã xác thực full partition/label (`FULL_PARTITION_AND_LABEL_VERIFIED`) khỏi 5 kịch bản `STATISTICS_ONLY_AUDIT` (thiếu full `.npy` cục bộ).
- Thêm `src/federated/w06_experiment_runner.py`: lập ma trận 18 lượt chạy sơ bộ (`experiment_matrix.json`, giữ nguyên các quyết định chờ mentor `D-02`, `D-05`, `DEC-002..009`) và smoke bridge fail-closed trên Python 3.10.11. **Phân biệt rõ** thí nghiệm sơ bộ (preliminary) với thí nghiệm chính thức sau khi chốt config `22/12`.
- Xuất artifacts nhẹ dưới `results/federated/week06/` (CSV, JSON, SVG) và tài liệu `docs/federated/README_W06_B2.md`.

## Verification & Upstream State
- **Tested base:** `d7d2acf` (trước khi `origin/main` tiến lên `9eef8ec` với PR #41, #44, #45, #46; chưa chạy lại regression trên `9eef8ec`).
- `tests/federated/test_w06_class_distribution.py`: **3 passed**
- `tests/federated tests/preprocessing tests/unit/data_validation -q`: **263 passed**
- **Reproduce:** `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/federated/test_w06_class_distribution.py -q`

## Remaining Blockers & Final Acceptance Limitations
- `models/w04_a2/mlp_baseline.py:23` dùng `datetime.UTC` (Python 3.11+), chặn `fl_e2e_bridge` trên Python 3.10.11 cục bộ.
- Chờ `22/12` chốt `experiment_config`, quyết định `D-02`, `D-05`, `DEC-002..009`, và 5 kịch bản Dirichlet full `.npy` từ B1.
