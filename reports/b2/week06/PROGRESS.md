# W06-B2 Progress & Session Summary

- **Task:** SGOD-P2-W06-B2 (`REQ-05`) | **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (`6621e42`) | **PR:** `#50` (Open, Ready for Review, Approved by `@Anh19205` at `875e4f9`)
- **Option 4 Code Worktree:** `D:\SGOD\worktrees\w06-cnn-integration` (base `aaf4ba1` / PR `#61`, uncommitted Option 4 changes: `src/integration/fl_e2e_bridge.py`, `scripts/w06_run_fl_rounds.py`, `tests/federated/test_w06_option4_prepartition.py`)
- **Latest `origin/main`:** `4311ae5` (PR `#61` merged at `8261372`)

## Đã hoàn thành & xác minh (26/12/2026)
1. **12/12 CNN Scaled Runs (`results/federated/week06/cnn_scaled/`):** đã commit & push (`e770883`), giữ nguyên làm baseline scaled.
2. **Chẩn đoán & khắc phục `CRITICAL_SEQUENCE_PARTITION_MISMATCH`:**
   - Giữ lượt chạy chẩn đoán gốc (`outputs/week06_cnn_full/runs/iid_K5_seed42_s42`: `0.9918 -> 0.5824`) làm bằng chứng lỗi phân mảnh chuỗi khi chia IID theo dòng.
   - Triển khai **Option 4** (pre-partition causal sequence windows trên continuous TRAIN stream, giữ `0%` leakage với `global/val` & `global/test`, được nhóm đồng thuận) + kiểm thử (`8 passed` Option 4 + E2E; `10 passed` `tests/w06`; `263 passed` regression).
3. **9/9 Option 4 Full-Scale 1D-CNN FL Runs COMPLETED & VERIFIED (`outputs/week06_cnn_full_option4/`, `val_rows=1,912,480`, `226` rounds tổng, `24.23h` wall-time, `0` failed rounds, `0` rejected updates):**
   - `iid_K5_seed42` (3 seeds `42,43,44`): `macro_f1=0.999650±0.000068`, `weighted_f1=0.999895`, `precision_macro=0.999455`, `attack_roc_auc=0.999999`, `attack_average_precision=0.999994`, `benign_fpr=0.000102`
   - `label_K5_a0.5_nsiid_seed42` (3 seeds `42,43,44`): `macro_f1=0.999373±0.000354`, `weighted_f1=0.999810`, `precision_macro=0.998977`, `attack_roc_auc=0.999998`, `attack_average_precision=0.999992`, `benign_fpr=0.000195`
   - `label_K5_a0.5_seed42` (pure Dirichlet, 3 seeds `42,43,44`): `macro_f1=0.999584±0.000019`, `weighted_f1=0.999877`, `precision_macro=0.999413`, `attack_roc_auc=0.999998`, `attack_average_precision=0.999992`, `benign_fpr=0.000109`
4. **Đóng gói artifact nhẹ (`results/federated/week06/cnn_full_option4/`):** 9 file nhẹ (`fl_runs.csv`, `fl_comparison.csv`, `client_round_all.csv`, 3 PNGs, `fl_runs_full_with_auc_ap.csv`, `fl_comparison_full_with_auc_ap.csv`, `full_metrics_9runs_option4.json`), không chứa `.pt`, `.npy`, hoặc raw logs.

## Cổng & việc còn chờ
- Đồng bộ source code Option 4 từ `w06-cnn-integration` vào nhánh PR `#50` (hoặc commit theo phê duyệt của user).
- `configs/w06/experiment_config_w06.json` vẫn giữ nhãn `w06-1.0.0-proposed`.
- `global/test` và `--final-test` vẫn giữ **LOCKED**.
