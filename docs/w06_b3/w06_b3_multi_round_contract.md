# Hợp đồng & Thiết kế SGOD-P2-W06-B3 (Multi-round FL & Client/Round Metrics)

## 1. Mục tiêu nhiệm vụ
- Chạy **nhiều round Federated Learning (FedAvg)** trên các kịch bản phân chia dữ liệu của B1 (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `label_K5_a0.5_seed42`, `label_K5_a0.1_nsiid_seed42`).
- Lưu đầy đủ metrics theo từng **round** và từng **(round, client)** theo schema dùng chung với B2 (`src/w06/fl_log.py`).

## 2. Tham số thực nghiệm (`configs/w06/experiment_config_w06.json`)
- **K = 5 clients**, `min_fit_clients = 2`, `local_epochs = 1`, `batch_size = 512`, `learning_rate = 0.001`.
- **Số round tối đa:** `50` rounds, **Early stopping patience:** `5` (chọn checkpoint theo `val_macro_f1`, hòa thì chọn `val_loss` thấp hơn).
- **Seeds:** `42, 43, 44`.
- **Tập test toàn cục (`global/test`):** Khóa đến cuối cùng, chỉ đánh giá 1 lần bằng `--final-test` sau khi chốt checkpoint.

## 3. Cấu trúc đầu ra (`outputs/w06_b3/<run_name>/`)
| File | Nội dung |
| :--- | :--- |
| `run_config.json` | Tham số chạy, git commit, `smoke` flag, danh sách client & `checkpoint_sha256` |
| `round_metrics.csv` | 1 dòng/round (`val_loss`, `val_accuracy`, `val_macro_f1`, `val_attack_recall`, `val_false_positive_rate`, `val_f1_*`, `round_seconds`) |
| `client_round_metrics.csv` | 1 dòng/(round, client) (`num_samples`, `weight_fraction`, `train_loss`, `accepted`, `c3_payload_bytes`, `weights_sha256`, `fit_seconds`, `local_val_*`) |
| `confusion/round_XXX.json` | Ma trận nhầm lẫn 5×5 trên `global/val` từng round |
| `best_round.json` | Round tốt nhất theo `val_macro_f1` / `val_loss` |
| `best_global_state.pt` | Trọng số global model tại round tốt nhất |
| `final_test.json` | Kết quả đánh giá trên `global/test` (khi chạy với `--final-test`) |
