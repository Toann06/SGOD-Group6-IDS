# SGOD-P2-W06-B3 — Multi-round FL & Client/Round Metrics

Artifact W06-B3 chạy **nhiều round Federated Learning (FedAvg)** trên các kịch bản IID và Non-IID của B1 (`W06_scaled_subsample_data` hoặc full export), tái sử dụng bridge W05-A2/C2/C3 (`src/integration/fl_e2e_bridge.py` + `FLServer.start_next_round()`) và ghi đầy đủ metrics theo từng `client` và từng `round`.

## Input & Dependencies

- Bridge A2 PR #42 (`src/integration/fl_e2e_bridge.py`) + checkpoint W5-A2 (`checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt` hoặc `b_22_best.pt`).
- Dữ liệu B1:
  - Thử nghiệm thu nhỏ: `../SGOD-P2-W06/SGOD-P2-W06-B/SGOD-P2-W06-B1/W06_scaled_subsample_data` (cần truyền `--scaled-subsample`).
  - Dữ liệu đầy đủ: thư mục export chứa `<scenario>/client_0..4/train` và `global/{val,test}`.
- Cấu hình chung: `configs/w06/experiment_config_w06.json` (50 rounds, 1 local epoch, patience 5, seeds 42/43/44).

## Cách chạy (Python 3.11+)

```powershell
# 1. Chạy unit tests W06-B3
python -m unittest discover -s tests/w06 -v

# 2. Smoke check 3 rounds trên W06_scaled_subsample_data (IID)
python scripts/w06_run_fl_rounds.py `
  --scenario iid_K5_seed42 `
  --export-root ..\SGOD-P2-W06\SGOD-P2-W06-B\SGOD-P2-W06-B1\W06_scaled_subsample_data `
  --scaled-subsample `
  --rounds 3 `
  --out-dir outputs/w06/check_iid

# 3. Chạy đầy đủ theo config (ví dụ Non-IID alpha=0.5, seed 42, kèm client drift)
python scripts/w06_run_fl_rounds.py `
  --scenario label_K5_a0.5_nsiid_seed42 `
  --export-root <EXPORT_ROOT> `
  --seed 42 `
  --eval-clients `
  --final-test `
  --out-dir outputs/w06/label_a0.5_nsiid_s42

# 4. Tổng hợp bảng & biểu đồ so sánh
python scripts/w06_summarize_fl.py outputs/w06/iid_K5_seed42_s42 outputs/w06/label_K5_a0.5_nsiid_seed42_s42 --out results/w06_summary
```

## Đầu ra mỗi lần chạy (`--out-dir`)

- `round_metrics.csv`: Metrics global validation theo từng round (`val_loss`, `val_accuracy`, `val_macro_f1`, `val_attack_recall`, `val_false_positive_rate`, `val_f1_*`, `round_seconds`).
- `client_round_metrics.csv`: Metrics theo từng `(round, client)` (`num_samples`, `weight_fraction`, `train_loss`, `accepted`, `c3_payload_bytes`, `weights_sha256`, `fit_seconds`).
- `confusion/round_XXX.json`, `best_round.json`, `best_global_state.pt`, `round_history_c2.json`, `run_config.json`, `final_test.json` (nếu truyền `--final-test`).

