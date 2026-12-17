# SGOD-P2-W07-A3 — Tổng hợp Báo cáo Định lượng Cuối GD2 & Hội tụ FL

- **Task ID:** `SGOD-P2-W07-A3` (`Deadline: 27/12/2026`)
- **Owner:** **A3 — Nguyễn Thị Trúc Ngân**
- **Branch:** `feature/P2-W07-A3-phase2-final-metrics`
- **Status (`17/12/2026`):** `PARSER_AND_BASELINE_READY_PENDING_W06_AND_B3_C2_LOGS`

## 1. Cấu trúc Namespace (`W07-A3`)
- `src/w07_a3/fl_convergence.py` — Parser & validator log FL (`round_id`, `client_id`, `metric_name`, `timestamp`, `model_version`, `condition` IID/Non-IID), phát hiện thiếu vòng (`PARTIAL_ROUNDS`), trích xuất per-class `DoS/Fuzzy/Gear/RPM`, vẽ đồ thị hội tụ FL.
- `scripts/w07_a3/run_w07_a3_summary.py` — CLI tổng hợp báo cáo GD2.
- `tests/w07_a3/test_w07_a3_final_metrics.py` — Kiểm thử đơn vị & parser log (không tạo log FL giả).
- `results/w07_a3/` — CSV/JSON tổng hợp + `SHA256SUMS.txt`.
- `reports/a3/week07/A3_W07_Phase2_Final_Metrics_Report.md` — Báo cáo cuối GD2.

## 2. Lệnh chạy
```powershell
python -B -m pytest tests/w07_a3 -p no:cacheprovider -v
python -B scripts/w07_a3/run_w07_a3_summary.py --w05-results-dir results/w05_a3 --out-dir results/w07_a3
ruff check --target-version py310 src/w07_a3 scripts/w07_a3 tests/w07_a3
```
