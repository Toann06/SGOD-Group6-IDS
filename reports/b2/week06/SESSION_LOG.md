# W06-B2 Session Log

- **2026-12-24 (Member Confirmation):** Commit/push `782968d` (4 file checkpoint W06).
- **2026-12-24 (CNN Discovery & Integration Verification):**
  - Fetch `origin/main` `b8499af` (PR `#62` C2) và nhánh CNN `origin/feature/SGOD-P2-W06-C3-validate-model-weights` tại `aaf4ba1` (PR `#61`, `@Anh19205`).
  - Tạo worktree cô lập `D:\SGOD\worktrees\w06-cnn-integration` (detached HEAD `aaf4ba1`).
  - Kiểm thử trên `.venv-w06-py311`: `65 passed` (C3/FL/CNN), `10 passed` (B3 runner), và CNN FL smoke 5 clients × 512 rows (`7.065s`, `53.76 MiB`).
- **2026-12-24 (CNN Scaled Experiments — 9/12 Completed):**
  - Sinh 3 bộ scaled datasets (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42` + `global/val` 10%) bằng `scripts/w06_make_subsample.py` vào `D:\SGOD\SGOD-B2\outputs\week06_scaled_subsample`.
  - Chạy tuần tự 9/9 runs khả dụng (`EXIT=0`, `0` failed, `0` rejected, `mock=0`).
- **2026-12-24 (B1 Packages Inspection + Pure Dirichlet 3 Runs + 12/12 Deliverables):**
  - Kiểm tra `D:\SGOD\W06_scaled_subsample_data.zip`: giải nén sang `D:\SGOD\SGOD-B2\outputs\week06_b1_scaled_extracted\`, `SHA256SUMS.txt` `85/85 OK`, đối chiếu `22/22` `.npy` bit-identical và `11/11` `metadata.csv` khớp nội dung (CRLF normalized). Xác nhận có `label_K5_a0.5_seed42` scaled (`195,878` dòng) và bonus `label_K5_a0.1_nsiid_seed42` scaled (`195,238` dòng).
  - Kiểm tra `D:\SGOD\W06_B2_B3_support_package.zip`: `0` file dữ liệu full-scale; phân biệt `results/w06_mock_demo/` (`MOCK`) vs `results/w06_prelim_scaled/` (B1 MLP 23f scaled).
  - Chạy hoàn tất 3 runs `label_K5_a0.5_seed42` (seeds `42, 43, 44`) → `EXIT=0` (`s42`: `best=3`, `0.9896`, `258s`; `s43`: `best=3`, `0.9908`, `228.1s`; `s44`: `best=4`, `0.9905`, `254.99s`).
  - Kiểm định toàn bộ 12/12 runs (`ALL_12_RUNS_ASSERTIONS_PASSED`, `110` rounds, `550/550` accepted, `c3_payload_bytes=104340`, `missing_sha=0`, `mock=0`), tính `weighted_f1` & `macro_precision` từ confusion matrix.
  - Tổng hợp bảng/biểu đồ mới vào `D:\SGOD\SGOD-B2\outputs\week06_cnn_scaled\summary_12runs\` (giữ nguyên `summary\` 9-run cũ).
  - Sao chép 10 file artifact nhẹ (~340 KB) vào `D:\SGOD\worktrees\w06\results\federated\week06\cnn_scaled\`.
  - Đo RAM khả dụng (`~2.78 GiB` free / `15.21 GiB` total) và tính footprint full-scale (`~3.79 GiB` raw arrays, `~4.3–5.3 GiB` peak RSS) + runtime (`~429.7s/round`, `10.74–53.71h` cho 9 runs).
  - Cập nhật docs/checkpoints W06 (chưa stage/commit/push/merge).
