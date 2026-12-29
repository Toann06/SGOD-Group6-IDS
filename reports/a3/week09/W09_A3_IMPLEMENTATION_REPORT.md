# BÁO CÁO TRIỂN KHAI KỸ THUẬT (`SGOD-P3-W09-A3` — BEFORE-AFTER METRICS)

- **Mã nhiệm vụ:** `SGOD-P3-W09-A3` (`REQ-09`)
- **Owner:** Nguyễn Thị Trúc Ngân (`A3` · `@trucngan1612`)
- **Reviewer đề xuất:** Trương Trọng Tấn (`A2` · `@trongtan0079`, đối chiếu chéo với `SGOD-P3-W09-A2`)
- **Nhánh:** `feature/P3-W09-A3-before-after-metrics` (đối chiếu trên `origin/main` `ad56598`, phiên bản `v1.2.1`)

---

## 1. Mục tiêu REQ-09 & Kết quả Khảo sát Phụ thuộc

1. **Yêu cầu gốc (`REQ-09`):** Thực hiện kiểm thử giả lập thay đổi model update / poisoning và báo cáo ranh giới, giới hạn của cơ chế hash Blockchain trong mạng Học liên kết CAN IDS. Trong phân công Tuần 9, `W09-A2` phụ trách chạy thực nghiệm `intact` vs `tampered` FL (`feature/P3-W09-A2-tampered-fl-run`), còn `W09-A3` phụ trách đo đạc, đối chứng **Before–After Metrics** theo từng kịch bản và đánh giá sự cải thiện/giới hạn một cách công bằng.
2. **Tình trạng phụ thuộc thực tế ngày 29/12/2026:**
   - **`W09-A2` (`AVAILABLE` trên nhánh remote `feature/P3-W09-A2-tampered-fl-run`, commit `70120c5`):** Đã hoàn tất 28 lượt chạy trên 2 checkpoint đóng băng thật (`MLP 23f v1.0.0`, `1D-CNN 23f v2.0.0`) và 92 sự kiện verify (`w09_a2_fl_integrity_matrix.csv`, `w09_a2_fl_integrity_summary.json`, `w09_a2_verify_audit_log.jsonl`), hiện **chưa merge lên `main`**.
   - **`W08-C3` (`PR #76`, `OPEN`) & `W09-B1` (`PR #80`, `OPEN`):** Chưa merge lên `main`, nên lượt chạy `W09-A2` dùng sổ cái mô phỏng tương thích `marked_local_mock_v2`.
   - **`W09-A4` (`PENDING`):** Chưa có nhánh/PR `W09-A4` riêng trên remote; `W09-A3` tách biệt rạch ròi phần đánh giá trên 28 kịch bản A2 và giữ trạng thái `PENDING_CFG_B_ONLINE_TELEMETRY` cho chỉ số độ trễ trực tuyến.

---

## 2. Kiến trúc Triển khai (`src/w09_a3/` & `scripts/w09_a3/`)

- **`before_after_metrics.py`:**
  - Bộ kiểm tra đầu vào chặt (`fail-closed`): kiểm tra đủ 28 cột CSV, kiểm tra bất biến `accepted + rejected == total_submissions`, đối chiếu chéo từng giá trị `CSV ↔ JSON` sai số `<= 1e-5`, và đối chiếu chéo `accepted/total` từng kịch bản giữa `JSONL ↔ CSV`.
  - **Trục 1 (`compute_within_round_records`):** Tính biến thiên trong một vòng FL (`W_{t-1} → W_t`) trên cả `Accuracy`, `Macro-F1`, `Benign FPR` và từng lớp `FNR` (`normal/dos/fuzzy/gear/rpm`), bảo vệ chia cho 0 qua `safe_relative_change_pct()`.
  - **Trục 2 (`compute_counterfactual_defense_pairs`):** Thực thi cổng tương đồng `assert_comparable_runs()` (khóa `model_label`, `model_version`, `baseline global_model_hash`, `dataset_scope`, `ledger_backend`) trên `5` cặp đối chứng chuẩn × `2` mô hình (`10` cặp).
  - **Security Event Aggregator (`compute_audit_log_security_kpis`):** Tái sử dụng `compute_hash_mismatch_detection_rate`, `compute_false_rejection_rate`, `compute_replay_rejection_rate`, và `compute_overhead_summary` từ `src/w08_a3/security_metrics.py`.
- **`visualization.py`:** Sinh 3 biểu đồ tổng quan bằng `Matplotlib (Agg)`, không chồng nhãn.
- **`reporting.py` & CLI `run_w09_a3_before_after.py`:** Hỗ trợ truyền `--w09-a2-root` để xử lý sạch nhánh phụ thuộc trước hoặc sau khi A2 merge vào `main`, tạo `CSV/JSON/PNG/Markdown` và tự động khóa bằng `results/w09_a3/SHA256SUMS.txt`.

---

## 3. Tóm tắt Kết quả Chính (`28` lượt thật từ `W09-A2`)

- **Lớp 1 Hash/Ledger (`HMDR`, `RRR`, `FRR`):** Chặn `8/8 (100%)` sửa đổi đường truyền/byte/NaN và `12/12 (100%)` phát lại/giả mạo metadata với `0/52 (0.0%)` từ chối nhầm. Khi sửa bit mũ (`transit_bit_flip_exp`), bật Verify Lớp 1 cứu `Macro-F1` `+15.12 pp` (MLP) và `+14.95 pp` (1D-CNN, giảm `Fuzzy FNR` `86.98 pp` và tăng `Benign FPR` `0.31 pp`).
- **Giới hạn `REQ-09` (Hash không ngăn được Compromised Poisoning):** `4/4 (100%)` lượt đầu độc có hash hợp lệ đi xuyên qua `layer1_hash_ledger`, đánh sập `Macro-F1` xuống `0.00%` (MLP) và `0.01%–0.02%` (1D-CNN). Bật đầy đủ `three_layer_gate` cách ly `4/4 (100%)` và khôi phục `Macro-F1` `+95.86 pp` (MLP) và `+97.98..98.00 pp` (1D-CNN).
- **Overhead (`SEC-M05`):** Giữ trạng thái `PENDING_CFG_B_ONLINE_TELEMETRY` cho tới khi có nhật ký benchmark trực tuyến `C2/C3/C4`.

## 4. Nghiệm thu v1.2.1

Bộ đọc đối chiếu số sự kiện của từng vai trò, mã từ chối và lớp từ chối trước khi tính KPI. Trên mỗi lượt, FNR của lớp Normal và Benign FPR dùng cùng tập mẫu Normal. Mọi cặp đối chứng phải cùng vòng FL. Khi có `models_audited`, mỗi model phải được đối chiếu với đúng một checkpoint trong danh mục.

Báo cáo nêu độc lập kết quả đường truyền và replay/metadata. Fig 2 dành một trục cho mỗi model, kể cả model đang chờ toàn bộ cặp. CLI kiểm tra đủ tên các đầu ra trước khi làm mới manifest.

W09-A3 `40/40`, A3 W06–W09 `122/122`, kèm W09-A2 `145/145`, tích hợp thêm PR #76 và #84 `166/166`.
