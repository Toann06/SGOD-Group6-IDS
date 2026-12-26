# SGOD-P2-W06-A2 — Causal `sequence_3d` 1D-CNN & LSTM Models (`model_version="2.0.0"`)

- **Owner:** A2 — Trương Trọng Tấn (`@trongtan0079`)
- **Task:** `SGOD-P2-W06-A2` (`z8tj1hzwf9`) — Thử nghiệm kiến trúc mới (`1D-CNN` & `LSTM`), tuning có kiểm soát trên dữ liệu HCRL thật, bàn giao cho `W06-A3` (Ngân), `W06-A4` (Nhi), `W06-A1` (Việt) và `W07-A2`.

## Cấu trúc gói bàn giao (Chuẩn C4)

```text
models/w06_a2/
  sequence_features.py     # Causal 23f/22f + source_line gap reset + log1p_clip + CausalSequenceDataset
  sequence_models.py       # CANConv1DNet (cnn1d_seq), CANLSTMNet (lstm_seq), save/verify_checkpoint()
training/w06_a2/
  train_w06_a2_models.py   # Pipeline 3-seed [42,43,44] x 2 models x 2 profiles + Val Temperature Scaling
tests/w06_a2/
  test_w06_a2_sequence_models.py  # 14 unit, anti-leakage, checkpoint guard & artifact tests
checkpoints/w06_a2/
  cnn1d_b2_baseline_a_23_best.{pt,meta.json}
  cnn1d_b2_baseline_b_22_best.{pt,meta.json}
  lstm_b2_baseline_a_23_best.{pt,meta.json}
  lstm_b2_baseline_b_22_best.{pt,meta.json}
results/w06_a2/
  predictions_{cnn1d,lstm}_{23f,22f}_seed{42,43,44}.npz  # 12 files, exact 15,002 sample_ids alignment
  w06_a2_3seeds_summary.json
  w06_a2_model_comparison.csv
  SHA256SUMS.txt
reports/a2/week06/
  Bao_cao_SGOD_P2_W06_A2.md
```

## Chạy nhanh kiểm thử & tái lập

```bash
# Chạy toàn bộ 14 bài test tự động
pytest tests/w06_a2/test_w06_a2_sequence_models.py -v

# Tái lập huấn luyện 12 lượt trên HCRL export dir (C1 purged temporal split)
python training/w06_a2/train_w06_a2_models.py <PATH_TO_HCRL_C1_EXPORT_DIR> --out-root .
```
