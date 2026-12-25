# SGOD-P2-W07-B3 — Ổn định Multi-round FL & Xuất Config / Checkpoints / Đồ thị

Artifact W07-B3 (`REQ-05`, `REQ-06`) kiểm chứng ổn định multi-round FL cho 2 kịch bản demo (`iid_K5_seed42` và `label_K5_a0.5_nsiid_seed42`), xuất snapshot config (`configs/w07_b3/w07_b3_demo_config.json`), manifest SHA-256 của checkpoint tốt nhất (`best_global_state.pt`), bảng tổng hợp và đồ thị hội tụ.

## Cách chạy

```powershell
# 1. Chạy unit tests W07-B3
python -m unittest discover -s tests/w07_b3 -v

# 2. Chạy ổn định 5 rounds trên W06_scaled_subsample_data & xuất artifact
python scripts/w07_b3/run_w07_b3_demo_export.py --export-root <PATH_TO_W06_scaled_subsample_data>
```

Đầu ra tổng hợp được ghi tại `outputs/w07_b3/summary/` (`checkpoint_manifest.json`, `stability_report.json`, `exported_config_snapshot.json`, `fl_comparison_scaled.csv`, `fl_runs_scaled.csv`, và các biểu đồ `.png`).
