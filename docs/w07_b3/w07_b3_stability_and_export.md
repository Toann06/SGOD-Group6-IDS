# Hợp đồng Ổn định Multi-round FL & Xuất Artifact Demo (`SGOD-P2-W07-B3`)

- **Task ID:** `SGOD-P2-W07-B3` | **REQ:** `REQ-05`, `REQ-06`
- **Tham chiếu:** `docs/w07_b1/README_W07_B1.md`, `configs/w06/experiment_config_w06.json`, `scripts/w06_run_fl_rounds.py`, `scripts/w06_summarize_fl.py`.

## 1. Tiêu chí ổn định Multi-round FL (`stability_gates`)
1. `failed_rounds == 0`: Không có round nào bị lỗi hoặc dừng bất thường (`server_status != "stopped"`).
2. `accepted_clients >= min_accepted_clients_per_round` (5/5 clients) ở mọi round `r >= 1`.
3. `best_round` được chọn theo `val_macro_f1` cao nhất (hòa thì chọn `val_loss` thấp nhất), `best_global_state.pt` tồn tại và tính được SHA-256.
4. Ngưỡng chất lượng tối thiểu trên tập val: `val_macro_f1 >= 0.95`, `val_false_positive_rate <= 0.02`.

## 2. Artifact xuất ra (`outputs/`)
- **Config:** `configs/w07_b3_demo_config.json` & `outputs/summary/exported_config_snapshot.json`
- **Checkpoints (local + manifest SHA-256):** `outputs/runs/<scenario>_s42/best_global_state.pt` (gitignore `.pt`) và `outputs/summary/checkpoint_manifest.json` (lưu `best_round`, `val_macro_f1`, `val_loss`, `sha256` để commit).
- **Bảng & Đồ thị:** `fl_comparison_scaled.csv`, `fl_runs_scaled.csv`, `curve_macro_f1_scaled.png`, `f1_per_class_scaled.png`, `client_train_loss_scaled.png`, và `stability_report.json`.
