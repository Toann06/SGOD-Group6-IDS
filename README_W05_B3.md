# SGOD-P2-W05-B3 — Flower client trên partition thật

Artifact W05-B3 nối local FL client với checkpoint MLP 18-feature/5-class của A và partition train đã chia sẵn bởi B1. Client thực hiện `fit`/`evaluate` theo batch, xuất parameters theo thứ tự `state_dict` và report/hash của weights để C2/C3 tích hợp FedAvg/serialization.

## Input bắt buộc

- A1/A2: `models/w04_a2/mlp_baseline.py`, checkpoint `mlp_hcrl_frame_18_real_100k.pt` và sidecar `.meta.json`.
- B1: `label_K5_a0.5_nsiid_seed42/client_0..4/train/{X.npy,y.npy,report.json}`.
- B1: `B1_val_test/val/{X.npy,y.npy,report.json}` dùng chung để evaluate.

Không copy raw CAN, tensor `.npy`, metadata CSV hoặc checkpoint vào Git.

## Chạy

```powershell
python -m unittest discover -s tests/w05_b3 -v
python scripts/w05_b3/run_local_round.py --a1-root <A1_CHECKOUT> --train-root <B1_ROOT>\label_K5_a0.5_nsiid_seed42 --val-dir <B1_ROOT>\B1_val_test\val --client-ids 0,1,2,3,4 --seed 42 --local-epochs 1 --batch-size 512 --output-dir outputs/w05_b3/real_run
```

`--max-train-batches` và `--max-eval-batches` chỉ dành cho smoke run có giới hạn; report luôn ghi hai giá trị này. `--seed` khóa RNG local vì MLP có dropout. B3 không chia lại raw data, không fit scaler theo client và không đổi class order. Profile/model/scaling cuối cùng và DEC-003 vẫn pending A1/A2/A3/Mentor.
