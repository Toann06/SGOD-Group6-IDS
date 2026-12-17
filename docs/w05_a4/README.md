# SGOD-P2-W05-A4 — Kiểm thử Độ bền vững, Độ nhạy CAN ID & Danh mục Lỗ hổng cho Tuần 6

- **Mã nhiệm vụ:** `SGOD-P2-W05-A4` (Giai đoạn 2 — Tuần 5, hạn chót `20/12/2026`)
- **Phụ trách:** **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, Nhóm 6 — UTH, `SGOD FL-BC-IDS`)
- **Đầu vào:** `P2-W5-A2` (`checkpoints/w05_a2/mlp_b2_baseline_{a_23,b_22}_best.{pt,meta.json}`, 6 tệp `results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz`) & `P2-W4-A4` (PR #31)
- **Người nhận đầu ra:** `A2` (nâng cấp `1D-CNN/LSTM` Tuần 6) & Mentor
- **Nhánh Git:** `feature/P2-W05-A4-robustness-and-error-audit`

## 1. Cấu trúc không gian tên `w05_a4/` (0 xung đột Git)

```text
SGOD-Group6-IDS/
├── docs/w05_a4/
│   └── README.md                                  # Hướng dẫn chạy & phạm vi bàn giao W05-A4
├── reports/a4/week05/
│   ├── Bao_cao_SGOD_P2_W05_A4.md                  # Báo cáo độ bền vững v1 & Danh mục lỗ hổng W06 (Markdown)
│   └── Bao_cao_SGOD_P2_W05_A4.pdf                 # Bản PDF sẵn sàng nộp ClickUp / Mentor
├── scripts/w05_a4/
│   ├── __init__.py
│   └── run_robustness_and_error_audit.py          # Script kiểm thử độ bền, độ nhạy CAN ID & error audit
├── tests/w05_a4/
│   ├── __init__.py
│   └── test_w05_a4_robustness.py                  # Bộ kiểm thử tự động (4/4 PASSED)
└── results/w05_a4/
    ├── robustness_audit_report.json               # Báo cáo kiểm định chi tiết (JSON)
    ├── ablation_23f_vs_22f_error_audit.csv        # Bảng lỗi & hiệu chuẩn 3 seeds (23f vs 22f)
    ├── perturbation_robustness_summary.csv        # Kết quả 31 kịch bản nhiễu biên / DLC / IAT / CAN ID
    ├── weakness_catalog_w06.json                  # Danh mục 6 lỗ hổng/điểm yếu cho A2 Tuần 6
    ├── SHA256SUMS.txt                             # Mã băm toàn vẹn (tách riêng trong results/w05_a4/)
    └── test_results.txt                           # Nhật ký chạy kiểm thử 100% Đạt
```

## 2. Cách chạy lại

```powershell
# 1. Chạy script kiểm thử độ bền, độ nhạy CAN ID và xuất toàn bộ artifacts vào results/w05_a4/
python -B scripts/w05_a4/run_robustness_and_error_audit.py

# 2. Chạy bộ kiểm thử tự động W05-A4
python -B -m unittest discover -s tests/w05_a4 -v
```

