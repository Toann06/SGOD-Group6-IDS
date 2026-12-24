# W06-B2 Blockers & Dependency Status

- **Updated:** `2026-12-24` | **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (pushed `e770883`) | **CNN ref:** `aaf4ba1` (PR `#61`) | **`origin/main`:** `b4beb12` (PR `#47`)
- **Resolved:**
  - `datetime.UTC` local env → `.venv-w06-py311`.
  - 12/12 CNN scaled runs + A3 validation metrics (`3fb9ab5`, `e770883`).
  - `label_K5_a0.5_seed42.zip` full-scale (`15/15` SHA-256 exact match, `9,777,415` dòng) & 5/5 junctions `week06_full_export_root` (`GLOBAL_TEST_OMITTED=True`).
  - First full-scale run `iid_K5_seed42` s42 completed cleanly (`exit=0`, `39.59 min`, peak RAM delta `~3.38 GiB`, steady `~2.07 GiB`).
- **Remaining Blockers (chưa hoàn tất full W06):**
  - **`CRITICAL_SEQUENCE_PARTITION_MISMATCH`:** Partition cấp dòng của B1 (`iid`/`nsiid`/`pure Dirichlet`: `avg_seg_len = 1.14–1.33`) xung đột trực tiếp với `CANConv1DNet sequence_3d L=16` (`max_line_gap=1`) đánh giá trên `full global/val` liên tục (`avg_seg_len = 50,000+`), làm `val_macro_f1` sụp từ `0.9918 → 0.6569 → 0.5824`. Lượt `iid_K5_seed42` s42 ban đầu được giữ làm **bằng chứng chẩn đoán**; nếu **Option 4** được duyệt (Cổng 1), **toàn bộ 9 lượt full-scale chính thức** phải chạy theo cùng giao thức Option 4 sửa đổi.
  - `RESOURCE_CONSTRAINT`: đo thực tế `~371.6s/round` (`6.19 min/round`, 12-core CPU, peak system RAM delta `~3.38 GiB`); ước tính cho 9 runs full-scale ≈ `~9.65h` (10r) / `~46.81h` (50r) (Option 4 giảm raw RAM xuống `~1.21 GiB`).
  - `NO_MID_RUN_RESUME`: runner không resume giữa chừng.
  - `LOCKED_FINAL_TEST` **(Cổng 2 — tách biệt với Cổng 1 duyệt Option 4):** `global/test` vẫn bị loại trừ và khóa tới khi hoàn tất 9 runs chính thức, freeze config & chốt checkpoint (`smoke=false`).
  - `PENDING_OFFICIAL_DECISION`: `configs/w06/experiment_config_w06.json` vẫn `w06-1.0.0-proposed`.
  - `UPSTREAM_PR_SYNC`: PR `#61` (`aaf4ba1`) cần đồng bộ với `origin/main` (`b4beb12`).
  - `PENDING_EXTERNAL_DEPENDENCY`: GD2 freeze (PR `#53`/`#60`) và official B+C hash contract (Draft v0.2).
