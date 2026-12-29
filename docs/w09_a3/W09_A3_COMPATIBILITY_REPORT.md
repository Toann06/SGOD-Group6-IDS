# BÁO CÁO KIỂM SOÁT TƯƠNG THÍCH W09-A3 VỚI W06–W08 (`SGOD-P3-W09-A3`)

- **Ngày kiểm tra:** 29/12/2026 (`v1.2.1`)
- **Nhánh đánh giá:** `feature/P3-W09-A3-before-after-metrics` (đối chiếu trên `origin/main` `ad56598`)
- **Phạm vi kiểm tra:** Toàn bộ gói W05–W08 (`src/w05_a3/`, `src/w06_a3/`, `src/w07_a3/`, `src/w08_a3/`), hợp đồng giao diện (`docs/model_interface.md`, `docs/fl_contract.md`, `docs/blockchain/hash_contract.md`) và gói đầu vào `W09-A2` (`feature/P3-W09-A2-tampered-fl-run`).

---

## 1. Bảng Kiểm tra Tính Tương thích Liên Tuần (§10)

| Tiêu chí kiểm tra | Kết quả | Chi tiết xác minh |
|---|---|---|
| **Tương thích interface & contract cũ** | **PASS** | Đọc đúng cấu trúc trường `ClientUpdatePackage`, `model_id/model_version`, mã lỗi `ERR_*`/`WEIGHTS_HASH_MISMATCH`/`NONCE_REUSE`/`QUARANTINE_SUSPECTED_POISONING` từ `docs/fl_contract.md` và `docs/blockchain/hash_contract.md`. |
| **Phá vỡ schema W06–W08 hay W09-A2** | **PASS (Zero breaking changes)** | Không sửa đổi bất kỳ cột CSV, khóa JSON hay API nào của `w05_a3`, `w06_a3`, `w07_a3`, `w08_a3` hoặc `w09_a2`. |
| **Tái sử dụng framework đã xác minh** | **PASS** | `src/w09_a3/before_after_metrics.py` nhập trực tiếp và tái sử dụng `compute_hash_mismatch_detection_rate`, `compute_false_rejection_rate`, `compute_replay_rejection_rate`, `compute_overhead_summary` và `DEFAULT_THRESHOLD_POLICY` từ `src.w08_a3.security_metrics`. |
| **Trùng lặp chức năng với W08-A3** | **NONE (Khác tầng nhiệm vụ)** | W08-A3 tập trung vào tĩnh trên trọng số đơn (`w08_a2_impact_matrix.csv`, 18 ca probe) và đặc tả Security Test Matrix ban đầu; W09-A3 mở rộng cho **vòng FL thực thụ** (`w09_a2`, 28 lượt tích hợp `FedAvg` + `92` sự kiện verify `audit_log.jsonl`) theo 2 trục Before–After (Pre/Post Round và Counterfactual Defense Pairs). |
| **Dependency vòng (Circular Dependencies)** | **PASS (None)** | Đồ thị phụ thuộc một chiều: `w08_a3.security_metrics` ← `w09_a3.before_after_metrics` ← `w09_a3.{reporting, visualization}` ← `scripts/w09_a3/`. `w05_a3..w08_a3` hoàn toàn không import `w09_a3`. |
| **Ảnh hưởng code thành viên khác / ranh giới thư mục** | **PASS (Isolated)** | Chỉ thao tác trong `src/w09_a3/`, `scripts/w09_a3/`, `tests/w09_a3/`, `docs/w09_a3/`, `results/w09_a3/`, `reports/a3/week09/`. Không chỉnh sửa tệp nào của `A1, A2, A4, B, C`. |
| **Kiểm thử hồi quy W06–W08 sau khi thêm W09-A3** | **PASS** | Chạy cùng phiên `pytest`: `W06-A3 (10/10)`, `W07-A3 (26/26)`, `W08-A3 (46/46)`, `W09-A3 (40/40)` — toàn bộ `122/122` ca liên tuần A3 (và `145/145` kèm `W09-A2`) `PASSED`. |

Kết quả tích hợp v1.2.1 trên `ad56598` và `70120c5`. W09-A3 `40/40`, A3 W06–W09 `122/122`, kèm W09-A2 `145/145`, tích hợp thêm PR #76 và #84 `166/166`.

---

## 2. Đề xuất điều chỉnh nhỏ hoặc đồng bộ cho GĐ3 (`W09–W10`, Chờ A2/B/C xác nhận — Không tự sửa)

1. **Tách riêng trường `layer` & telemetry `ms/bytes` ở W09-A2 / C2–C3 (`SEC-M05`):** Hiện `w09_a2_verify_audit_log.jsonl` chưa ghi trường thời gian `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms` và kích thước `bytes_tx/rx`. Đề nghị giữ nguyên schema hiện tại cho W09 review và bổ sung optional fields này trong nhánh tích hợp trực tuyến **Tuần 10 (`CFG-B vs CFG-A`)** để `W09-A3` gọi trực tiếp `compute_overhead_summary()` không cần viết parser mới.
2. **Định danh vai trò sự kiện (`submission_role`) ổn định:** Nhóm `W09-A3` ánh xạ dựa trên enum vai trò cố định trong `src/w09_a2/fl_integrity_runner.py`; nếu `W09-A4` bổ sung kịch bản replay/poisoning mới với `submission_role` khác, A4/A2 cần thông báo tên role để cập nhật `TRANSIT_TAMPER_ROLES` / `REPLAY_ROLES` / `POISON_ROLES` tương ứng.
