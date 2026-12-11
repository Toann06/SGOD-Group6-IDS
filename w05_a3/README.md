# SGOD-P2-W5-A3 — Metrics v1, Phase2Evaluator & CAN-ID Ablation (`w05_a3/`)

- **Task ID:** `P2-W5-A3` (`REQ-04`)
- **Owner:** `A3` | **Reviewer:** `A2`
- **Branch:** `feature/P2-W05-A3-metrics-v1-and-ablation`
- **Status:** `PARTIAL_WAITING_FOR_A2_CHECKPOINTS` *(code, `15/15` unit tests, W04 baseline evaluation và kiểm định tương thích FeatureSpec đã xong; đang chờ 6 tệp `.npz` `23f/22f` từ A2 theo mốc `17/12/2026`)*.

---

## 1. Cấu trúc Thư mục `w05_a3/`

```text
w05_a3/
├── README.md
├── A3_CHANGELOG.md
├── config/
│   ├── metrics_config.json               # Chính sách zero_division, label contracts & schema CSV
│   └── evaluation_config.json            # Danh mục 6 .npz W05 kỳ vọng + baseline W04 hiện có
├── src/
│   ├── metrics.py                        # Accuracy, Precision, Recall, F1 (per-class/macro/micro/weighted), 3-seed agg
│   ├── confusion_matrix.py               # Confusion Matrix (Actual rows x Predicted cols) + JSON/CSV/PNG
│   ├── phase2_evaluator.py               # Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
│   └── can_id_ablation.py                # Ablation 23f vs 22f & FeatureSpec compatibility auditor
├── scripts/
│   └── run_w05_a3_evaluation.py          # CLI chạy đánh giá, xuất CSV/JSON/PNG/SHA256SUMS
├── tests/
│   ├── test_metrics.py
│   ├── test_confusion_matrix.py
│   ├── test_phase2_evaluator.py
│   └── test_ablation.py
├── reports/
│   ├── METRICS_V1.md                     # Báo cáo Metrics v1 & bảng 3-seed
│   ├── ABLATION_23F_VS_22F.md            # Phân tích CAN-ID ablation 23f vs 22f
│   ├── EVALUATION_LOG.md                 # Nhật ký thực thi & hash artifacts
│   └── FEATURE_COMPATIBILITY_ISSUES.md   # Xung đột & blocker phát hiện khi đối chiếu repo
└── results/
    ├── metrics_v1.csv / metrics_v1.json
    ├── three_seed_summary.csv / .json
    ├── ablation_23f_vs_22f_summary.json
    ├── confusion_matrix/
    ├── figures/
    ├── a4_handover/
    ├── test_results.txt
    └── SHA256SUMS.txt
```

---

## 2. Hướng dẫn Tái lập (Reproducible Commands)

Chạy từ thư mục gốc repository `SGOD-Group6-IDS` (yêu cầu Python `>= 3.10`, `numpy`, `scikit-learn`, `matplotlib`, `pytest` — không phụ thuộc `torch`):

```powershell
# 1. Chạy toàn bộ 15 unit & integration tests
python -m pytest w05_a3/tests -v

# 2. Chạy pipeline đánh giá Metrics v1, Confusion Matrix, 3-Seed & Ablation
python w05_a3/scripts/run_w05_a3_evaluation.py
```

Khi A2 bàn giao các tệp `.npz` và `.meta.json` của `b2_baseline_a_23` và `b2_baseline_b_22` cho 3 seeds `[42, 43, 44]` vào đúng đường dẫn khai báo trong `w05_a3/config/evaluation_config.json`, chạy lại lệnh số 2 để tự động cập nhật `metrics_v1.{csv,json}`, `three_seed_summary`, Confusion Matrix và bảng `delta` 23f vs 22f.
