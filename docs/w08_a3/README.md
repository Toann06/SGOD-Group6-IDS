# SGOD-P3-W08-A3 — Định nghĩa Chỉ số Kiểm định Bảo mật GD3 & Ma trận Kiểm thử

- **Task ID:** `SGOD-P3-W08-A3` (`Phase 3 / GD3`)
- **Owner:** **A3 — Nguyễn Thị Trúc Ngân**
- **Branch:** `docs/P3-W08-A3-security-test-matrix`
- **Status:** `DEFINITION_AND_MATRIX_READY_PENDING_W08_A1_A4` *(Không có dữ liệu thực nghiệm GD3 giả lập)*

## 1. Phạm vi Namespace (`W08-A3`)
- `src/w08_a3/security_metrics.py` — Hàm tính và kiểm định `HMDR`, `FRR`, `RRR`, `ΔMacro-F1`, `ΔFNR`, `Overhead`, và schema `Security Test Matrix`.
- `scripts/w08_a3/generate_w08_a3_artifacts.py` — Sinh đặc tả JSON, Ma trận CSV/JSON và `SHA256SUMS.txt` tại `results/w08_a3/`.
- `tests/w08_a3/test_w08_a3_security_metrics.py` — Bộ kiểm thử đơn vị cho công thức bảo mật và tính nhất quán ma trận.
- `reports/a3/week08/A3_W08_Security_Metrics_and_Test_Matrix.md` — Tài liệu định nghĩa chỉ số và Security Test Matrix.

## 2. Lệnh kiểm tra và tái tạo Artifact
```powershell
python -B -m pytest tests/w08_a3 -p no:cacheprovider -v
python -B scripts/w08_a3/generate_w08_a3_artifacts.py
ruff check --target-version py310 src/w08_a3 scripts/w08_a3 tests/w08_a3
```
