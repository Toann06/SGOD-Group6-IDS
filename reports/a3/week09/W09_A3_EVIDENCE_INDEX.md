# CHỈ MỤC BẰNG CHỨNG (`SGOD-P3-W09-A3` — EVIDENCE INDEX)

Tài liệu này liên kết mọi kết luận, công thức và số liệu trong `W09-A3` về đúng nguồn kiểm chứng trên GitHub / gói tham khảo.

---

## 1. Nguồn Dữ liệu Thượng nguồn & Tham khảo trên GitHub

| Hạng mục | Nguồn Git / Nhánh | Commit SHA | Trạng thái | Tệp chứng cứ chính |
|---|---|---|---|---|
| **Hồ sơ hệ thống W06–W08** | `origin/main` + các nhánh remote `W06..W09` (nhóm A1–A4, B, C) | `ad56598` (`#71`, `#79` đã merge; 11 PR mở `#7, #8, #53, #63, #74, #76, #80..84`) | `SYNCED_WITH_MAIN` | Cây mã nguồn `origin/main` (`ad56598`) |
| **Kế thừa Metrics W08-A3** | `docs/P3-W08-A3-security-test-matrix` (PR `#70 MERGED`) | `749040a` / `04b5b11` | `MERGED_ON_MAIN` | `src/w08_a3/security_metrics.py`, `reports/a3/week08/A3_W08_Security_Metrics_and_Test_Matrix.md` |
| **Đầu vào thực nghiệm W09-A2** | `feature/P3-W09-A2-tampered-fl-run` (chưa merge `main`) | `70120c5` (sau `8527eea`) | `BRANCH_ONLY_READY` | `results/w09_a2/w09_a2_fl_integrity_matrix.csv` (`70e69086...`), `w09_a2_fl_integrity_summary.json` (`05501c6c...`), `w09_a2_verify_audit_log.jsonl` (`74e49fca...`) |
| **Tham khảo payload W09-B1 / B2** | `feature/P3-W09-B1-test-payload` (`PR #80 OPEN`) & `feature/P3-W9-B2-hash-roundtrip-malformed` (`PR #84 OPEN`) | `50eb1e9` / `7604fc6` | `OPEN` | `docs/w09_b1/README_W09_B1.md`, `docs/federated/README_W09_B2.md` |

---

## 2. Hiện vật Đầu ra Độc quyền của `W09-A3`

| Tệp / Thư mục | Vai trò & Bằng chứng |
|---|---|
| `src/w09_a3/__init__.py` | Điểm nhập mô-đun `w09_a3` |
| `src/w09_a3/before_after_metrics.py` | Thuật toán đối chứng 2 trục, cổng tương đồng & bảo vệ chia cho 0 |
| `src/w09_a3/visualization.py` | Sinh `3` biểu đồ PNG trực quan |
| `src/w09_a3/reporting.py` | Xuất bảng CSV, JSON tổng hợp, báo cáo `W09_A3_BEFORE_AFTER_ANALYSIS.md` và `SHA256SUMS.txt` |
| `scripts/w09_a3/run_w09_a3_before_after.py` | CLI tự động chạy và xác thực manifest |
| `tests/w09_a3/test_w09_a3_before_after_metrics.py` | Bộ kiểm thử `FIXTURE_ONLY` cô lập + xác minh `SHA256SUMS.txt` |
| `results/w09_a3/w09_a3_within_round_before_after.csv` | Bảng số liệu Trục 1 (`28` lượt thật từ W09-A2) |
| `results/w09_a3/w09_a3_defense_counterfactual_pairs.csv` | Bảng đối chứng Trục 2 (`10` cặp before/after defense) |
| `results/w09_a3/w09_a3_before_after_summary.json` | JSON chuẩn đầy đủ số liệu, provenance SHA-256 và mục PENDING |
| `results/w09_a3/figures/` (xem `FIGURE_PATHS` trong CLI v1.2.1) | 3 biểu đồ tổng hợp số liệu thật W09-A2 |
| `results/w09_a3/SHA256SUMS.txt` | Bản kê băm toàn vẹn mã nguồn, test, bảng biểu, hình ảnh & tài liệu W09-A3 |
| `reports/a3/week09/` & `docs/w09_a3/` | Đủ 7+ tài liệu theo chuẩn phân công Tuần 9 |
