# SGOD-P2-W05-B3 — Flower client trên partition thật

Artifact W05-B3 nối partition B1 18f đã chia sẵn vào bridge W05-A2/C3/C2: tạo feature causal 23f/22f, dùng `scaler_stats` từ checkpoint W5-A2, local fit, vận chuyển G3/G4 qua C3 và `finalize_round()` tại C2.

## Input bắt buộc

- A2: PR #42 (`src/integration/fl_e2e_bridge.py`) và checkpoint W5-A2 23f/22f.
- B1: `label_K5_a0.5_nsiid_seed42/client_0..4/train/{X.npy,y.npy,metadata.csv,report.json}`.

Không copy raw CAN, tensor `.npy`, metadata CSV hoặc checkpoint vào Git.

## Chạy

```powershell
python -m unittest discover -s tests/w05_b3 -v
python scripts/w05_b3/run_local_round.py --train-root <B1_ROOT>\label_K5_a0.5_nsiid_seed42 --client-ids 0,1,2,3,4 --checkpoint checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt --seed 42 --local-epochs 1 --batch-size 512 --output-dir outputs/w05_b3/real_run
```

Mặc định checkpoint 23f; truyền `--checkpoint checkpoints/w05_a2/mlp_b2_baseline_b_22_best.pt` để dùng 22f. `--max-train-batches` chỉ dành cho smoke run có giới hạn: bridge trả `n_k` là số unique samples thực tế đã học, không phải toàn partition. B3 không chia lại raw data, không tự fit scaler và không đổi class order. PR #42 là dependency bắt buộc trước khi chạy E2E; profile/model/scaling cuối cùng và DEC-003 vẫn pending A1/A2/A3/Mentor.
