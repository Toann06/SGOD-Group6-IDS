# W06-B2 Progress & Session Summary

- **Task:** SGOD-P2-W06-B2 (`REQ-05`)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (pushed `782968d`, PR `#50` Open/Ready for review; có cập nhật deliverable nhẹ + checkpoint cục bộ chưa stage/commit/push)
- **CNN Integration Worktree:** `D:\SGOD\worktrees\w06-cnn-integration` (detached HEAD `aaf4ba1`, PR `#61` của `@Anh19205`)
- **Latest observed `origin/main`:** `b8499af` (đã merge PR `#62` của C2)

## Đã hoàn thành thực thi (24/12/2026) — **12/12 CNN Scaled Runs (`SCALED` — không phải full-scale official)**
1. **Giải quyết dữ liệu scaled B1 (`W06_scaled_subsample_data.zip`):**
   - Giải nén an toàn sang `D:\SGOD\SGOD-B2\outputs\week06_b1_scaled_extracted\` (không ghi đè dữ liệu cũ).
   - `SHA256SUMS.txt`: **`85/85 OK, 0 fail`**.
   - Đối chiếu với bộ scaled tự sinh cục bộ (`global/val`, `iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`): **`22/22` file `.npy` bit-identical**, **`11/11` `metadata.csv` khớp nội dung** (sau chuẩn hóa CRLF/LF).
   - **Đã có & xác minh `label_K5_a0.5_seed42` (pure Dirichlet — SCALED):** `195,878` dòng (`w_max = 0.4646` tại `label-05`). Có thêm gói bonus `label_K5_a0.1_nsiid_seed42` (`195,238` dòng, chưa chạy).
   - Gói `W06_B2_B3_support_package.zip`: **không chứa dữ liệu `.npy`/`.zip`/`.npz` full-scale**. Đã tách bạch `results/w06_mock_demo/` (`8` file, `MOCK`) khỏi `results/w06_prelim_scaled/` (`446` file, B1 MLP 23f scaled sơ bộ).
2. **Hoàn tất 12/12 lượt chạy CNN scaled (`CANConv1DNet 23f`, `sequence_3d`, `L=16`, `cnn1d_b2_baseline_a_23_best.pt`, `rounds=50, patience=5, local_epochs=1, batch_size=512, lr=0.001, seeds=[42,43,44]`, `--eval-clients`, `--scaled-subsample`):**
   - `ALL_12_RUNS_ASSERTIONS_PASSED`: `110` rounds, `550/550` client updates `accepted=1`, `0` failed, `0` rejected, `mock=0`, `c3_payload_bytes=104340`, `missing_sha=0`.
   - Tổng hợp mean ± std (3 seeds, global val `191,377` dòng, round 0 baseline `macro_f1=0.5293`, `attack_recall=0.4785`, `fpr=0.0945`):

| Kịch bản | Nhãn | `macro_f1` | `weighted_f1`* | `macro_prec`* | `attack_recall` | `benign_fpr` | `min_class_f1` | `best_r` / `rounds` | `w_max` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iid_K5_seed42` | `SCALED` | `0.9909±0.0005` | `0.9971±0.0002` | `0.9863±0.0021` | `0.9968±0.0008` | `0.0028±0.0003` | `0.9760±0.0030` | `3.33` / `8.33` | `0.2002` |
| `label_K5_a0.5_nsiid_seed42` | `SCALED` | `0.9906±0.0004` | `0.9970±0.0002` | `0.9870±0.0005` | `0.9955±0.0003` | `0.0027±0.0001` | `0.9764±0.0011` | `2.67` / `7.67` | `0.2371` |
| `label_K5_a0.5_seed42` | `SCALED` | `0.9903±0.0005` | `0.9969±0.0001` | `0.9858±0.0015` | `0.9960±0.0005` | `0.0029±0.0002` | `0.9752±0.0024` | `3.33` / `8.33` | `0.4646` |
| `time_K5_seed42` | `SCALED / EXPLORATORY` | `0.9860±0.0006` | `0.9961±0.0002` | `0.9759±0.0009` | `0.9981±0.0002` | `0.0043±0.0002` | `0.9499±0.0027` | `7.33` / `12.33` | `0.2010` |

   - `*` Tính chính xác từ `confusion/round_{best_round:03d}.json` (`derived_metrics_12runs.json`).
   - **Không có / chưa chạy:** `attack_roc_auc` và `attack_average_precision` (cần predicted probabilities, runner không lưu); `--final-test` **chưa chạy** (bộ scaled không có `global/test`, tập test vẫn khóa).
3. **Deliverables nhẹ đã copy vào repo (`results/federated/week06/cnn_scaled/`, ~340 KB, không có `.pt`/`.npy`/raw data):**
   - `fl_runs_scaled.csv`, `fl_comparison_scaled.csv`, `client_round_all_scaled.csv`
   - `curve_macro_f1_scaled.png`, `f1_per_class_scaled.png`, `client_train_loss_scaled.png`
   - `derived_metrics_12runs.json`, `empirical_runtime_and_full_plan_12runs.json`, `scaled_dataset_verification.json`, `b1_scaled_zip_verification.json`
4. **Ước lượng full-scale thực nghiệm từ 12 runs / 110 rounds (`empirical_runtime_and_full_plan_12runs.json`):**
   - `fit_rate = 0.0408s / 1k train samples`, `val_191k = 3.03s` → **`~429.7s/round`** (không `--eval-clients`) → 1 run: **`~1.19h` (10r) / `~5.97h` (50r)**; 9 runs: **`~10.74h` (10r) / `~53.71h` (50r)**.
   - RAM ước tính cho full-scale `9.78M` train + `1.91M` val + client lớn nhất (`label_K5_a0.5_seed42` `4.55M` dòng): **`~3.79 GiB` raw arrays (`~4.3–5.3 GiB` peak RSS)** so với **`~2.78 GiB` RAM trống hiện tại**.

## Chưa hoàn thành / Blocked (KHÔNG tuyên bố hoàn tất full W06)
- `label_K5_a0.5_seed42` **full-scale** (`9,777,415` dòng): thiếu 20 file export từ B1 (`client_0..4/train/{X.npy,y.npy,metadata.csv,report.json}`).
- Full-scale runs (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `label_K5_a0.5_seed42`): chưa chạy do RAM trống thấp (`~2.78 GiB`) và thời lượng CPU ước tính `10.74–53.71h`.
- `attack_roc_auc`, `attack_average_precision` (cần evaluator lưu xác suất dự đoán) và `--final-test` (chờ khóa checkpoint chính thức).
- Official config lock (`configs/w06/experiment_config_w06.json` vẫn `w06-1.0.0-proposed`).
