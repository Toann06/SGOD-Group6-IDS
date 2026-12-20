# PR Draft — SGOD-P2-W06-B2 (REQ-05)

**Title:** `feat(B2): W06 class distribution audit and IID vs Non-IID experiment preparation (SGOD-P2-W06-B2)`
**Target branch:** `main` <- `feature/P2-W6-B2-class-distribution-experiments`
**Task / Owner:** `SGOD-P2-W06-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `24/12/2026`
**PR State:** **Draft** (giữ nguyên Draft cho tới khi chốt `22/12` `experiment_config` và hoàn tất thí nghiệm chính thức `24/12`).

## Summary
- Kiểm toán phân bố 5 lớp trên toàn bộ 8 kịch bản B1 (`w06_class_distribution.py`), tách bạch 3 kịch bản core `FULL_PARTITION_AND_LABEL_VERIFIED` khỏi 5 kịch bản `STATISTICS_ONLY_AUDIT`.
- Chuẩn bị `experiment_matrix.json` và chạy kiểm chứng FL E2E sơ bộ trên `.venv-w06-py311` (Python `3.11.9` + `torch==2.6.0+cpu`, giải quyết blocker `datetime.UTC`) cho cả 3 kịch bản core (`preliminary_core3_fl_smoke.json`, gắn nhãn **`PRELIMINARY_NOT_OFFICIAL_ACCEPTANCE`**).

## Verification
- `tests/federated/test_w06_class_distribution.py` + `tests/integration/test_fl_e2e_w05.py` (`.venv-w06-py311`): **7 passed**
- `tests/federated tests/preprocessing tests/unit/data_validation -q` (`.venv-w06-py311`): **263 passed**
- Dependency manifest: `reports/b2/week06/environment_py311_versions.txt`
