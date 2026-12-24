# PR Draft — SGOD-P2-W06-B2 (REQ-05)

**Title:** `feat(B2): W06 class distribution audit and 12-run CNN scaled FL evidence (SGOD-P2-W06-B2)`
**Target branch:** `main` <- `feature/P2-W6-B2-class-distribution-experiments`
**Task / Owner:** `SGOD-P2-W06-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `24/12/2026`
**PR State:** **Ready for review (scaled deliverables)** — chưa tuyên bố hoàn tất full-scale official.

## Summary
- Kiểm toán phân bố 5 lớp trên toàn bộ 8 kịch bản B1 (`w06_class_distribution.py`, 0 sai lệch `n_k`).
- Hoàn tất **12/12 CNN scaled FL runs** (`CANConv1DNet 23f`, `sequence_3d`, `L=16`, commit upstream `aaf4ba1` / PR `#61`, Python `3.11.9` + `torch==2.6.0+cpu`): `iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `label_K5_a0.5_seed42` (từ `W06_scaled_subsample_data.zip`, `SHA256 85/85 OK`, `22/22` `.npy` bit-identical), và `time_K5_seed42` (`EXPLORATORY`).
- Toàn bộ kết quả nhẹ (`CSVs`, `PNGs`, `JSON` verification/derived metrics/runtime plan, ~340 KB) nằm tại `results/federated/week06/cnn_scaled/` (không chứa `.pt`, `.npy`, raw data).

## Key Results (`SCALED` — global val `191,377` rows, 3 seeds, `round 0 = 0.5293`)
- `iid_K5_seed42`: `macro_f1=0.9909±0.0005`, `weighted_f1=0.9971±0.0002`, `fpr=0.0028±0.0003`
- `label_K5_a0.5_nsiid_seed42`: `macro_f1=0.9906±0.0004`, `weighted_f1=0.9970±0.0002`, `fpr=0.0027±0.0001`
- `label_K5_a0.5_seed42` (pure Dirichlet): `macro_f1=0.9903±0.0005`, `weighted_f1=0.9969±0.0001`, `fpr=0.0029±0.0002`, `w_max=0.4646`
- `time_K5_seed42` (`EXPLORATORY`): `macro_f1=0.9860±0.0006`, `weighted_f1=0.9961±0.0002`, `fpr=0.0043±0.0002`

## Limitations & Remaining Work
- Chưa chạy **full-scale** (`label_K5_a0.5_seed42` full export còn thiếu từ B1; RAM host `~2.78 GiB` trống so với `~4.3–5.3 GiB` peak RSS; runtime CPU ước tính `10.74–53.71h` cho 9 runs).
- `attack_roc_auc` và `attack_average_precision` chưa có (cần predicted probabilities); `--final-test` chưa chạy (test vẫn khóa).
- `configs/w06/experiment_config_w06.json` vẫn `w06-1.0.0-proposed`; PR `#61` (`aaf4ba1`) cần sync với `origin/main` (`b8499af`).

## Verification
- `ALL_12_RUNS_ASSERTIONS_PASSED`: `110` rounds, `550/550` accepted, `c3_payload_bytes=104340`, `missing_sha=0`, `mock=0`.
- `tests/federated/test_w06_class_distribution.py` + `tests/integration/test_fl_e2e_w05.py` (`.venv-w06-py311`): **7 passed**.
- Combined B2 regression (`.venv-w06-py311`): **263 passed**.
- CNN/B3 targeted tests trên `aaf4ba1`: **65 passed** + **10 passed**.
