# SGOD-P2-W06-B2 — Class Distribution Verification & CNN Scaled FL Experiments (REQ-05)

- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (base `d7d2acf`, latest pushed `782968d`, PR `#50`)
- **Owner:** B2 — Huỳnh Nhật Huy | **Reviewer:** B1
- **CNN Upstream Reference:** `origin/feature/SGOD-P2-W06-C3-validate-model-weights` @ `aaf4ba10384a59857b82894067fb30cb34245bef` (PR `#61`)
- **Python Environment:** Python `3.11.9` (`torch==2.6.0+cpu`, `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `pytest==9.2.0`; local B2 env: `.venv-w06-py311`)

## 1. Phạm vi triển khai
1. `src/federated/w06_class_distribution.py`:
   - `audit_b1_client_stats()`: kiểm tra phân bố 5 lớp trên toàn bộ 8 kịch bản B1 (`results/client_stats/v1/client_summary.csv`), đối chiếu `expected_num_samples.json` (0 mismatches).
   - `export_w06_distribution_artifacts()`: xuất `w06_8scenario_b1_stats_audit.json`, `w06_node_class_distribution.csv`, `w06_scenario_comparison.csv`, và `w06_8scenario_tv_heterogeneity.svg`.
2. `src/federated/w06_experiment_runner.py`:
   - `build_experiment_matrix()` và `run_bounded_fl_smoke_on_scenario()` (gọi `src/integration/fl_e2e_bridge.py::run_fl_e2e_round`).
3. **Bằng chứng thực nghiệm CNN 23f scaled (12/12 runs, `results/federated/week06/cnn_scaled/`):**
   - `fl_runs_scaled.csv`, `fl_comparison_scaled.csv`, `client_round_all_scaled.csv` (`550` client updates, `mock=0`)
   - `curve_macro_f1_scaled.png`, `f1_per_class_scaled.png`, `client_train_loss_scaled.png`
   - `derived_metrics_12runs.json` (kèm `weighted_f1`, `macro_precision` tính từ confusion matrix), `empirical_runtime_and_full_plan_12runs.json`
   - `scaled_dataset_verification.json`, `b1_scaled_zip_verification.json` (`SHA256 85/85 OK`, `22/22` `.npy` bit-identical)

## 2. Kết quả 12/12 CNN Scaled Runs (`SCALED` — không phải full-scale official)
Model: `CANConv1DNet` (`cnn1d_seq` v2.0.0, `sequence_3d`, `L=16`, `b2_baseline_a_23`, checkpoint SHA-256 `40a7e17a14b8d0f51c7b4a2dc0e875486db2e9aed0ac2741ede2d8696b624b8d`).
Working params (`w06-1.0.0-proposed`): `rounds=50`, `patience=5`, `local_epochs=1`, `batch_size=512`, `lr=0.001`, `min_fit_clients=2`, `seeds=[42,43,44]`, `--scaled-subsample --eval-clients`.
Round 0 baseline (global val `191,377` dòng): `macro_f1=0.5293`, `attack_recall=0.4785`, `fpr=0.0945`.

| Kịch bản | Nhãn | `macro_f1` | `weighted_f1`* | `macro_prec`* | `attack_recall` | `benign_fpr` | `min_class_f1` | `best_r` / `rounds` | `w_max` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iid_K5_seed42` | `SCALED` | `0.9909±0.0005` | `0.9971±0.0002` | `0.9863±0.0021` | `0.9968±0.0008` | `0.0028±0.0003` | `0.9760±0.0030` | `3.33` / `8.33` | `0.2002` |
| `label_K5_a0.5_nsiid_seed42` | `SCALED` | `0.9906±0.0004` | `0.9970±0.0002` | `0.9870±0.0005` | `0.9955±0.0003` | `0.0027±0.0001` | `0.9764±0.0011` | `2.67` / `7.67` | `0.2371` |
| `label_K5_a0.5_seed42` | `SCALED` | `0.9903±0.0005` | `0.9969±0.0001` | `0.9858±0.0015` | `0.9960±0.0005` | `0.0029±0.0002` | `0.9752±0.0024` | `3.33` / `8.33` | `0.4646` |
| `time_K5_seed42` | `SCALED / EXPLORATORY` | `0.9860±0.0006` | `0.9961±0.0002` | `0.9759±0.0009` | `0.9981±0.0002` | `0.0043±0.0002` | `0.9499±0.0027` | `7.33` / `12.33` | `0.2010` |

`*` Tính chính xác từ `confusion/round_{best_round:03d}.json`.

## 3. Hướng dẫn tái lập (pinned `aaf4ba10384a59857b82894067fb30cb34245bef`)
- **Dataset provenance:** Giải nén `W06_scaled_subsample_data.zip` từ B1 (`SHA256SUMS.txt`: `85/85 OK`, khớp `22/22` `.npy` bit-identical với `scripts/w06_make_subsample.py --f 0.02 --val-f 0.10 --block 200 --seed 42`) vào `<EXPORT_ROOT>`.
```powershell
# Checkout commit aaf4ba10384a59857b82894067fb30cb34245bef (PR #61) trong worktree cô lập
<PYTHON_311> -u scripts/w06_run_fl_rounds.py `
  --scenario <SCENARIO> `
  --export-root <EXPORT_ROOT> `
  --checkpoint checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt `
  --seed <42|43|44> --scaled-subsample --eval-clients `
  --out-dir <RUNS_OUT_DIR>\<SCENARIO>_s<SEED>

# Tổng hợp 12 runs (4 scenarios x 3 seeds: 42, 43, 44)
<PYTHON_311> scripts/w06_summarize_fl.py `
  <12_RUN_DIRS> --out <SUMMARY_OUT_DIR>
```

## 4. Hạn chế & phần việc còn thiếu
- **Full-scale chưa chạy:** thiếu 20 file export full-scale của `label_K5_a0.5_seed42` từ B1; host RAM hiện `~2.78 GiB` trống so với `~4.3–5.3 GiB` peak RSS ước tính; thời lượng CPU ước tính `~429.7s/round` (`1.19–5.97h`/run, `10.74–53.71h` cho 9 runs khi tắt `--eval-clients`). Lưu ý: tắt `--eval-clients` chỉ bỏ đánh giá client cục bộ (`local_val_*` columns), không đổi training/FedAvg/RNG/`best_round`.
- **Metrics & final test:** `attack_roc_auc` và `attack_average_precision` không thể suy từ confusion matrix (cần predicted probabilities); `--final-test` chưa chạy (bộ scaled không có `global/test`, test vẫn khóa).
- **Upstream sync & config lock:** `configs/w06/experiment_config_w06.json` vẫn `w06-1.0.0-proposed`; PR `#61` (`aaf4ba1`) cần rebase/merge với `origin/main` (`b8499af`).


## 5. Kết quả 9/9 Option 4 Full-Scale 1D-CNN FL Runs (`results/federated/week06/cnn_full_option4/`)
- **Bối cảnh & khắc phục lỗi:** Chạy full-scale IID ban đầu (`iid_K5_seed42`, seed 42) ghi nhận `CRITICAL_SEQUENCE_PARTITION_MISMATCH` (`val_macro_f1` tụt từ `0.9918` xuống `0.5824`) do chia từng dòng làm đứt quãng `source_line` (~80% cửa sổ `L=16` bị reset còn 1 khung). Phương án **Option 4** (dựng cửa sổ nhân quả `L=16` trên luồng Train liên tục trước khi gán về đúng Client B1; giữ `0%` leakage sang `global/val` và `global/test`) đã được nhóm đồng thuận và triển khai tại `D:\SGOD\worktrees\w06-cnn-integration` (dựa trên `aaf4ba1` / PR `#61` đã merge vào `origin/main`).
- **Tổng quan thực nghiệm (`9/9 runs`, `global/val = 1,912,480` dòng, `5` segments):** `226` rounds tổng, `24.23` giờ CPU wall-time, `0` failed rounds, `0` rejected client updates, `cm_exact_match = True` trên 9/9 runs (`--final-test` giữ LOCKED).

| Kịch bản | Nhãn | `macro_f1` | `weighted_f1` | `precision_macro` | `attack_roc_auc` | `attack_ap` | `benign_fpr` | `best_r` / `rounds` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `iid_K5_seed42` | `FULL-SCALE OPTION 4` | `0.999650±0.000068` | `0.999895` | `0.999455` | `0.999999` | `0.999994` | `0.000102` | `16.67` / `21.67` |
| `label_K5_a0.5_nsiid_seed42` | `FULL-SCALE OPTION 4` | `0.999373±0.000354` | `0.999810` | `0.998977` | `0.999998` | `0.999992` | `0.000195` | `21.00` / `26.00` |
| `label_K5_a0.5_seed42` | `FULL-SCALE OPTION 4` | `0.999584±0.000019` | `0.999877` | `0.999413` | `0.999998` | `0.999992` | `0.000109` | `22.67` / `27.67` |

- **Hướng dẫn tái lập Option 4 (trên worktree có `fl_e2e_bridge.py` + `w06_run_fl_rounds.py --prepartition-train-windows`):**
```powershell
<PYTHON_311> -u scripts/w06_run_fl_rounds.py `
  --scenario <iid_K5_seed42|label_K5_a0.5_nsiid_seed42|label_K5_a0.5_seed42> `
  --export-root <FULL_EXPORT_ROOT> `
  --checkpoint checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt `
  --seed <42|43|44> --prepartition-train-windows `
  --out-dir <OUT_DIR>\<SCENARIO>_s<SEED>
```
- **Lưu ý đồng bộ code:** 3 file code/test Option 4 (`src/integration/fl_e2e_bridge.py`, `scripts/w06_run_fl_rounds.py`, `tests/federated/test_w06_option4_prepartition.py`) đang nằm trên worktree `D:\SGOD\worktrees\w06-cnn-integration` (dựa trên `aaf4ba1` / PR `#61`) và cần được đồng bộ/commit theo phê duyệt Git trước khi merge cuối cùng.
