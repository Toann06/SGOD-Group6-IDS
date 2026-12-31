# BẢNG KIỂM BÀN GIAO CHO REVIEWER (`A2 – Trương Trọng Tấn`) — `SGOD-P3-W09-A3`

- **Nhiệm vụ được review:** `SGOD-P3-W09-A3` (`REQ-09` — Before-After Metrics)
- **Người thực hiện (Owner):** Nguyễn Thị Trúc Ngân (`A3`)
- **Người kiểm tra (Reviewer được phân công):** Trương Trọng Tấn (`A2` · `SGOD-P3-W09-A2`)
- **Nhánh GitHub đề xuất:** `feature/P3-W09-A3-before-after-metrics` (đối chiếu trên `origin/main` `ad56598`, phiên bản `v1.2.1`)
- **Trạng thái review:** `PENDING_REVIEW_BY_A2` *(Chưa tự xác nhận PASS thay cho Reviewer)*

Kết quả kiểm thử kỹ thuật v1.2.1. W09-A3 `40/40`, A3 W06–W09 `122/122`, kèm W09-A2 `145/145`, tích hợp thêm PR #76 và #84 `166/166`.

---

## 1. Checklist Reviewer Kiểm tra Sản phẩm A3

*(Reviewer A2 tích dấu và phản hồi từng mục khi rà soát)*

- [ ] Xác nhận sáu mục `P1-R01..03` và `P2-R01..03` theo changelog. Kiểm tra đủ 23 đường dẫn, bao gồm tên của cả ba PNG.
- [ ] **Phạm vi Ownership:** Chỉ thay đổi/thêm trong `src/w09_a3/`, `scripts/w09_a3/`, `tests/w09_a3/`, `docs/w09_a3/`, `results/w09_a3/`, `reports/a3/week09/`; không sửa mã nguồn của A1, A2, A4, B, C.
- [ ] **Đầu vào W09-A2 & Provenance:** Xác nhận 3 mã SHA-256 đầu vào trong `results/w09_a3/w09_a3_before_after_summary.json` khớp chính xác với nhánh `feature/P3-W09-A2-tampered-fl-run` (`70120c5`).
- [ ] **Tách biệt 2 trục Before–After:** Trục 1 (`Before Round W_{t-1} -> After Round W_t`) và Trục 2 (`Counterfactual Before Defense -> After Defense`) không bị nhầm lẫn hay trộn số liệu.
- [ ] **Metrics & Chia cho 0:** Kiểm tra xử lý `before == 0.0` → `N/A_ZERO_BASELINE` cho tỷ lệ tương đối; giữ `HMDR/FRR/RRR` kế thừa nhất quán từ `src/w08_a3/security_metrics.py`.
- [ ] **Tính trung thực mục PENDING:** Xác nhận `SEC-M05` Overhead giữ `PENDING_CFG_B_ONLINE_TELEMETRY`, ngưỡng nghiệm thu giữ `PENDING_MENTOR`, và các bài test dùng dữ liệu tự tạo có nhãn rõ `FIXTURE_ONLY` trong `tests/w09_a3/`.
- [ ] **Tái lập CLI & Kiểm thử:** Chạy thành công các lệnh dưới đây từ thư mục gốc repository:
  ```powershell
  python -B -m pytest -p no:cacheprovider -v tests/w09_a3 tests/w06_a3 tests/w07_a3 tests/w08_a3 tests/w09_a2
  ruff check --target-version py310 src/w09_a3 scripts/w09_a3 tests/w09_a3
  ```
- [ ] **Biểu đồ & Manifest toàn vẹn:** Kiểm tra trực quan 3 ảnh PNG tại `results/w09_a3/figures/` và đối chiếu `results/w09_a3/SHA256SUMS.txt`.

---

## 2. Ghi nhận Đối chiếu Chéo `W09-A2` ← (`A3` là Reviewer của `A2`)

Trong quá trình nạp và kiểm tra 100% đầu ra `70120c5` của `SGOD-P3-W09-A2`, phân hệ `W09-A3` xác nhận các điểm kỹ thuật khách quan sau:
1. Toàn bộ `28` hàng CSV, `28` đối tượng JSON và `92` sự kiện `JSONL` của `W09-A2` khớp nhau 1–1 (sai số `< 1e-6`), tổng `accepted + rejected == total_submissions` trên 28/28 lượt.
2. Kiểm chứng tách tập dữ liệu hợp lý: client local train dùng các lát `train/` rời nhau, `L3 probe` dùng `val/` độc lập (`2,000` mẫu, chưa có `Gear/RPM`), và mọi chỉ số before/after khóa trên `15,002` mẫu `test/`.
3. Điểm lưu ý để thảo luận ở Tuần 10 trước khi chốt `main`: (i) mở rộng `val/` probe phân tầng đủ 5 lớp và chạy `> 1` vòng FL; (ii) tích hợp `blockchain.simulator.PermissionedHashLedger` sau khi `PR #76` merge; (iii) ghi thêm telemetry độ trễ/bytes (`ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`, `bytes_tx/rx`) cho `SEC-M05`. *(Nhận xét kỹ thuật chi tiết — trạng thái review chính thức chờ phản hồi qua lại giữa A2 và A3 trên GitHub PR).*

---

## 3. Mẫu Nội dung Pull Request (Chỉ sử dụng khi được phép mở PR)

- **Title:** `[P3-W9-A3] Before-After Metrics & Defense Counterfactual Evaluation (REQ-09)`
- **Base:** `main` ← **Compare:** `feature/P3-W09-A3-before-after-metrics`
- **Reviewer đề xuất:** `trongtan0079` (`A2`)
- **Upstream note:** Bảng kết quả `results/w09_a3/` được tính từ hiện vật thật của `feature/P3-W09-A2-tampered-fl-run` (`70120c5`) và được xác minh toàn vẹn qua SHA-256; không chỉnh sửa tệp nào ngoài namespace `W09-A3`.
