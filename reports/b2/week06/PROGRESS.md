# W06-B2 Progress & Session Summary

- **Task:** SGOD-P2-W06-B2 (`REQ-05`)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (base pushed `3fb9ab5`, PR `#50` Open/Ready for review)
- **CNN Upstream Commit:** `aaf4ba10384a59857b82894067fb30cb34245bef` (PR `#61` của `@Anh19205`, worktree cô lập `w06-cnn-integration`)
- **Latest observed `origin/main`:** `b8499af` (đã merge PR `#62` của C2)

## Đã hoàn thành thực thi (24/12/2026) — **12/12 CNN Scaled Runs + Đầy đủ A3 Metrics v1 trên `global/val` (`SCALED`, validation-only)**
1. **12/12 lượt chạy CNN scaled đã commit & push tại `3fb9ab5`** (`110` rounds, `550/550` updates accepted, `0` failed, `0` rejected, `mock=0`, `c3_payload_bytes=104340`).
2. **Hoàn tất tính `attack_roc_auc`, `attack_average_precision`, `fnr_*` (A3 Metrics v1):**
   - Dùng trực tiếp `src.w05_a3.metrics.compute_classification_metrics` + `best_global_state.pt` đã lưu (không retrain) trên `global/val` (`191,377` dòng, `39,866` segments, `attack_pos=31,377`, `normal=160,000`, `y_bin=(y!=0)`, `p_attack=clip(1-P(normal), 0, 1)`).
   - **Kiểm định nhất quán:** `EXACT_CM_ALL=True` (`12/12` confusion matrices khớp chính xác từng ô, `val_loss diff = 0.00e+00`, tổng `62.89s`).
   - Artifacts mới (không ghi đè file cũ): `results/federated/week06/cnn_scaled/{full_metrics_12runs.json, fl_runs_scaled_with_auc_ap.csv, fl_comparison_scaled_with_auc_ap.csv}`.

| Kịch bản | Nhãn | `f1_macro` | `f1_weighted` | `attack_roc_auc` | `attack_ap` | `benign_fpr` | `attack_recall` | `fnr_fuzzy` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `iid_K5_seed42` | `SCALED` | `0.9909±0.0005` | `0.9971±0.0002` | `0.999737±0.000091` | `0.999249±0.000083` | `0.002806` | `0.996813` | `0.015379` |
| `label_K5_a0.5_nsiid_seed42` | `SCALED` | `0.9906±0.0004` | `0.9970±0.0002` | `0.999774±0.000026` | `0.999189±0.000171` | `0.002683` | `0.995485` | `0.018939` |
| `label_K5_a0.5_seed42` | `SCALED` | `0.9903±0.0005` | `0.9969±0.0001` | `0.999073±0.000148` | `0.998080±0.000174` | `0.002896` | `0.995995` | `0.016894` |
| `time_K5_seed42` | `SCALED / EXPLORATORY` | `0.9860±0.0006` | `0.9961±0.0002` | `0.999882±0.000036` | `0.999464±0.000182` | `0.004323` | `0.998120` | `0.008939` |

   *(Tất cả chỉ số trên là quan sát trên `global/val` của dữ liệu **`SCALED`**, không phải `final-test` và không suy diễn nhân quả vượt quá phạm vi thực nghiệm thu nhỏ.)*

3. **Giao thức Final-Test:**
   - `global/test` tồn tại cục bộ (`2,027,224` dòng) nhưng theo `configs/w06/experiment_config_w06.json`, `docs/w06/REVIEW_CHECKLISTS.md`, `docs/w06_b3/w06_b3_multi_round_contract.md`: **khóa đến cuối cùng, chỉ chạy `--final-test` 1 lần sau khi chốt checkpoint chính thức (`smoke=false`)** → giữ **LOCKED**.
4. **Cập nhật B1 & Đánh giá Full-Scale Readiness:**
   - **B1 (Nguyễn Thế Hiệp) xác nhận:** sẽ bàn giao bản full-scale `label_K5_a0.5_seed42` trong tối nay **24/12/2026** (không hỏi lại, không tự sinh lại cục bộ).
   - **Kiểm tra GPU/CPU trong runner (`aaf4ba1`):** `scripts/w06_run_fl_rounds.py`, `src/integration/fl_e2e_bridge.py`, `models/w06_a2/sequence_models.py` hiện **100% CPU-only** (không có `cuda`, `.to(device)`, `num_workers`, `pin_memory`). Dùng GPU trên Colab **không tự tăng tốc** nếu chưa được phép vá code upstream; ngoài ra `seen_indices: set[int]` + `streams` + `client_tensors` + `CausalSequenceDataset` copy mảng gây áp lực RAM (`~3.79 GiB` raw arrays, `~4.3–5.3 GiB` peak RSS).
   - **Tài nguyên host đo lúc 18:04:** `CPU=12`, `RAM_AVAIL=2.68 GiB / 15.21 GiB (82% load)` (dao động `2.68–3.33 GiB`), `DISK_D_FREE=69.76 GiB`, `torch==2.6.0+cpu`, `CUDA_AVAILABLE=False`, `nvidia-smi=NOT_FOUND`.
   - **Dung lượng dữ liệu full-scale đã đo:**
     - `B1_train_iid.zip`: `123.14 MiB` (`1.33 GiB` giải nén)
     - `train_label_a0.5_nsiid.zip`: `122.20 MiB` (`1.33 GiB` giải nén)
     - `B1_train_time.zip`: `107.31 MiB` (`1.33 GiB` giải nén)
     - `B1_val_test.zip`: `42.20 MiB` (`0.54 GiB` giải nén)
     - Checkpoint `cnn1d_b2_baseline_a_23_best.pt`: `108,681` bytes
     - Tổng upload cho 3 kịch bản core + `val_test` (chờ ZIP `label_K5_a0.5_seed42` tối nay): **`~410–420 MiB` nén (`~4.53 GiB` giải nén)**.
   - **Phục hồi gián đoạn (interruption recovery):** `w06_run_fl_rounds.py` **không có** resume giữa chừng (chỉ lưu `best_global_state.pt` sau mỗi round tốt hơn, không lưu optimizer/round state để nối tiếp). Phục hồi ở mức **từng run** (kiểm tra `<OUT_DIR>/best_round.json` trước khi chạy).

## Chưa hoàn thành / Blocked (KHÔNG tuyên bố hoàn tất full W06)
- Chờ B1 bàn giao `label_K5_a0.5_seed42` **full-scale** (tối 24/12/2026).
- Chưa chạy 9 runs full-scale (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `label_K5_a0.5_seed42`; `10.74–53.71h` CPU ước tính, RAM host trống `2.68–3.33 GiB`).
- `--final-test`: **LOCKED** chờ chốt checkpoint chính thức & config freeze (`w06-1.0.0-proposed`).
