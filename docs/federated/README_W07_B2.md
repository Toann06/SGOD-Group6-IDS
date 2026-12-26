# SGOD-P2-W07-B2 — Dataset, Seed, Checkpoint & FL-Log Reproducibility Validation (REQ-05)

- **Branch:** `feature/P2-W7-B2-reproducibility-validation`
- **Base `main`:** `d7d2acf`
- **Owner:** B2 — Huỳnh Nhật Huy
- **Reviewer:** B1

## 1. Phạm vi triển khai
- `src/federated/w07_reproducibility.py`:
  - `verify_dataset_and_partition_reproducibility()`: đối chiếu `dataset_identity_hash` giữa `dataset_manifest.json` và `split_manifest.json`, kiểm tra `reproducibility_test.reproducible` và 3 kịch bản core W05 (`phase4_scenarios_summary.json`).
  - `verify_a2_a3_multiseed_reproducibility()`: xác thực 2 frozen checkpoints (`mlp_b2_baseline_a_23_best.pt`, `mlp_b2_baseline_b_22_best.pt`) và đối chiếu `f1_macro` 3 seeds (`42, 43, 44`) giữa `results/w05_a2/w05_a2_3seeds_summary.json` và `results/w05_a3/three_seed_summary.json` trong ngưỡng `metric_atol=1e-6`.
  - `compare_fl_round_logs()`: công cụ so sánh FL round logs theo chế độ `same-seed` (yêu cầu khớp `global_model_hash_after` và `loss_diff <= metric_atol`) hoặc `cross-seed` (theo dõi biến thiên có kiểm soát).

## 2. Kết quả kiểm thử đã xác thực
- `tests/federated/test_w07_reproducibility.py`: **3 passed**.
- Combined B2 regression (`tests/federated tests/preprocessing tests/unit/data_validation -q`): **263 passed**.
- `results/federated/week07/dataset_partition_reproducibility.json`: `PASS` (`dataset_identity_match=true`, `split_sample_reproducible=true`, 3 core scenarios PASS, 5 remaining B1 scenarios `NOT_VERIFIABLE`).
- `results/federated/week07/a2_a3_multiseed_reproducibility.json`: `PASS` (`compared_seed_runs=6`, `max_a2_a3_macro_f1_diff=0.0 <= 1e-6`, cả 2 frozen checkpoints khớp `model_signature` và `state_dict_sha256`).

## 3. Hạn chế & nghiệm thu cuối
- Chưa thể tuyên bố nghiệm thu cuối W07 trước khi có frozen FL logs/checkpoints từ các lượt chạy W06 chính thức sau `22/12` và `25/12` (GD2 feature freeze).
