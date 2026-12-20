# ClickUp Report Draft — SGOD-P2-W06-B2 (REQ-05)

- **Trạng thái:** Implementation Ready / Preliminary Core-3 FL Verified (`PRELIMINARY_NOT_OFFICIAL_ACCEPTANCE`)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments`
- **Đã hoàn thành:**
  1. Kiểm toán phân bố 5 lớp từng node trên 8 kịch bản B1 (`9,777,415` dòng train/kịch bản, 0 sai lệch `n_k`), đối chiếu `results/w06_b1/manifests/` (`c275129`).
  2. Dựng `.venv-w06-py311` (Python `3.11.9` + `torch==2.6.0+cpu`), giải quyết blocker `datetime.UTC`, chạy thành công 1-round FL E2E sơ bộ trên 3 kịch bản core (`5/5` clients, `10,240` mẫu/kịch bản, `0` lỗi).
  3. Kiểm thử trên `.venv-w06-py311`: **7 passed** (W06 + FL E2E), **263 passed** (regression).
- **Chờ mốc ngoài:** `22/12` chốt `experiment_config`, `D-02`, `D-05`, `DEC-002..009`, và 5 kịch bản Dirichlet full `.npy` trước deadline `24/12`.
