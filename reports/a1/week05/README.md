# SGOD-P2-W05-A1 — Model Interface v1.0 & Integration PR Review

- **Task ID:** `SGOD-P2-W05-A1` (Phase 2 — Week 5, Gate 1: `17/12/2026`, FL Gate: `19/12/2026`)
- **Owner:** **A1 — Nguyễn Quốc Việt** (Group 6, UTH — `SGOD FL-BC-IDS`)
- **Branch:** `feature/P2-W05-A1-lock-interface-and-pr-review`
- **Merge Dependency:** Khuyến nghị merge sau `PR #35` (`P2-W5-A2`). Nếu chạy trên `main` chưa có `PR #35`, các test phụ thuộc `models.w05_a2` sẽ tự bỏ qua an toàn (`pytest.importorskip`) và vẫn chạy đầy đủ kiểm định checkpoint legacy W04 `18f`.

## 1. Danh mục tệp bàn giao (chuẩn C4 — 0 tệp rác ở gốc)
- `docs/model_interface.md` — Đặc tả khóa kỹ thuật `v1.0` (`TECHNICAL_LOCK_PENDING_MENTOR`), hợp nhất sạch bản W04/W05, không còn mâu thuẫn schema hay tiêu đề trùng.
- `reports/a1/week05/A1_W05_Integration_PR_Review.md` — Biên bản rà soát tích hợp đầy đủ cho `main (147d3a0)` và các PR `#35` (A2), `#34` (A3), `#33` (B2), `#32` (C3), `#30` (B1), kèm danh sách blocker & cổng nghiệm thu `19/12`.
- `tests/w05_a1/test_contract.py` — Bộ `8` kiểm thử hợp đồng liên nhóm (`18f/23f/22f`, `6` `.npz` alignment, `FLServer` C2, `LocalSoftmaxClient` B3, cầu nối `C3 → C2` và `B2 → A2`).
- `reports/a1/week05/README.md` — Tài liệu hướng dẫn chạy kiểm thử và tái lập.
- `reports/a1/week05/SHA256SUMS.txt` — Mã băm kiểm chứng toàn vẹn toàn bộ tệp bàn giao.

## 2. Lệnh kiểm thử nhanh
```powershell
# Chạy bộ kiểm thử hợp đồng A1
python -B -m pytest tests/w05_a1/test_contract.py -p no:cacheprovider -v

# Kiểm tra lint chuẩn Python 3.10+
python -m ruff check --target-version py310 tests/w05_a1/test_contract.py
```
