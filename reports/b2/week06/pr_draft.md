# PR Draft — SGOD-P2-W06-B2 (REQ-05)

**Title:** `feat(B2): W06 class distribution audit, 12-run scaled & 9-run Option 4 full-scale CNN FL evidence (SGOD-P2-W06-B2)`
**Target branch:** `main` <- `feature/P2-W6-B2-class-distribution-experiments`
**Task / Owner:** `SGOD-P2-W06-B2` / B2 (Huỳnh Nhật Huy) | **PR:** `#50` (Open, Ready for Review)

## Summary
- Kiểm toán phân bố 5 lớp trên 8 kịch bản B1 (`w06_class_distribution.py`, 0 sai lệch `n_k`).
- Hoàn tất **12/12 CNN scaled FL runs** (`results/federated/week06/cnn_scaled/`).
- Phát hiện & khắc phục `CRITICAL_SEQUENCE_PARTITION_MISMATCH` (`0.9918 -> 0.5824` khi chia IID theo dòng) bằng **Option 4** (pre-partition causal sequence windows `L=16` trên continuous TRAIN stream, giữ `0%` leakage với `global/val` & `global/test`).
- Hoàn tất **9/9 Option 4 full-scale 1D-CNN FL runs** (`3` kịch bản core × `3` seeds `42/43/44`, `226` rounds tổng, `0` failed rounds, `0` rejected updates, `global/val = 1,912,480` dòng). Kết quả nhẹ nằm tại `results/federated/week06/cnn_full_option4/` (không chứa `.pt`, `.npy`, raw logs).

## Key Results — Full-Scale Option 4 (`global/val` = 1,912,480 rows, 3 seeds, `ddof=0` / `ddof=1`)
- `iid_K5_seed42`: `macro_f1=0.999650±0.000068`, `weighted_f1=0.999895`, `precision_macro=0.999455`, `attack_roc_auc=0.999999`, `attack_average_precision=0.999994`, `benign_fpr=0.000102`
- `label_K5_a0.5_nsiid_seed42`: `macro_f1=0.999373±0.000354`, `weighted_f1=0.999810`, `precision_macro=0.998977`, `attack_roc_auc=0.999998`, `attack_average_precision=0.999992`, `benign_fpr=0.000195`
- `label_K5_a0.5_seed42` (pure Dirichlet): `macro_f1=0.999584±0.000019`, `weighted_f1=0.999877`, `precision_macro=0.999413`, `attack_roc_auc=0.999998`, `attack_average_precision=0.999992`, `benign_fpr=0.000109`

## Limitations & Gates
- `configs/w06/experiment_config_w06.json` vẫn giữ nhãn `w06-1.0.0-proposed`.
- `global/test` và `--final-test` chưa chạy (giữ LOCKED).
- Option 4 giới hạn ở ranh giới cửa sổ `L=16` trong tập `Train` (một số khung lịch sử có thể nằm trước ranh giới client trong `Train`, `0%` leakage sang `Val/Test`).
