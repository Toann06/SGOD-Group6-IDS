# SGOD-P2-W06-A3 — Đối chứng Công bằng `MLPBaseline (W5)` vs `1D-CNN / LSTM (W6)`

- **Task ID:** `SGOD-P2-W06-A3` (`Deadline: 24/12/2026`)
- **Owner:** **A3 — Nguyễn Thị Trúc Ngân**
- **Branch:** `feature/P2-W06-A3-model-comparison-charts`
- **Status (`20/12/2026`):** `COMPLETE` *(Đã kiểm chứng đủ `18/18` lượt `observed` trên cùng `15.002` mẫu Test HCRL: `6` lượt `MLPBaseline W05` + `12` lượt `1D-CNN/LSTM W06` từ `W06-A2` `261f1e9`, `ddof = 1`, `14` biểu đồ PNG, `36/36 SHA256SUMS OK`)*

## 1. Cấu trúc Namespace (`W06-A3`)
- `src/w06_a3/model_comparison.py` — Kế thừa `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` từ `src/w05_a3/`, kiểm tra danh tính checkpoint (`model_id`, `seed`, `feature_profile`), tổng hợp `ddof=1`, so sánh ghép cặp và vẽ biểu đồ.
- `scripts/w06_a3/run_w06_a3_comparison.py` — CLI chạy đối chứng công bằng trên cả `23f` (`b2_baseline_a_23`) và `22f` (`b2_baseline_b_22`).
- `tests/w06_a3/test_w06_a3_comparison.py` — Kiểm thử đơn vị và tích hợp trên fixture gắn nhãn `SYNTHETIC`.
- `results/w06_a3/` — CSV/JSON kết quả, đồ thị `figures/*.png`, `confusion_matrix/`, `SHA256SUMS.txt`.
- `reports/a3/week06/A3_W06_Model_Comparison_Report.md` — Báo cáo đối chứng.

## 2. Lệnh chạy
```powershell
python -B -m pytest tests/w06_a3 -p no:cacheprovider -v
python -B scripts/w06_a3/run_w06_a3_comparison.py --w05-a2-root . --w06-a2-root . --out-dir results/w06_a3
ruff check --target-version py310 src/w06_a3 scripts/w06_a3 tests/w06_a3
```
