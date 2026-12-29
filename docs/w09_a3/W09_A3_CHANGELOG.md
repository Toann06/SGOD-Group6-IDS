# CHANGELOG — SGOD-P3-W09-A3 (`Before-After Metrics`)

## v1.2.1 — 29/12/2026

- **P1-R01.** Kiểm tra đúng số lượt gửi theo từng vai trò trong 14 kịch bản A2. Tách replay khỏi giả mạo metadata và đối chiếu chín mã từ chối với lớp xử lý.
- **P1-R02.** Khi có `models_audited`, mỗi mô hình đã chạy phải có một bản ghi duy nhất. Hai lượt đối chứng phải cùng vòng FL.
- **P1-R03.** Đánh giá riêng hai nhóm bằng chứng, nêu nguồn probe và đếm số vòng từ dữ liệu đầu vào.
- **P2-R01.** Kiểm tra tập 23 đường dẫn của gói bàn giao và đủ bảy đầu ra trước khi cập nhật manifest. Ba ảnh phải đúng tên.
- **P2-R02.** Fig 2 giữ từng mô hình đang chờ và đánh dấu `N/A` khi thiếu Macro-F1 ở một trong hai phía.
- **P2-R03.** Kiểm tra FNR của Normal khớp Benign FPR trước và sau tổng hợp trong sai số `1e-5`.
- Bổ sung 21 ca pytest. W09-A3 `40/40`, A3 W06–W09 `122/122`, kèm W09-A2 `145/145`, tích hợp thêm PR #76 và #84 `166/166`.
- Hai CSV và JSON tổng hợp giống từng byte với v1.0, v1.1 và v1.2.

## v1.2.0 — 29/12/2026 (Kiểm định đầu vào và báo cáo động)
- **P1-01 & P2-01/P2-02 (`src/w09_a3/before_after_metrics.py`, `reporting.py`):** Bắt buộc và đối chiếu chéo đầy đủ `delta_accuracy`, `delta_macro_f1`, `delta_benign_fpr`, cả 5 lớp `per_class_fnr` (`normal..rpm`) bao gồm hỗ trợ đồng nhất `None` khi lớp không có mẫu, bắt buộc `total_samples_aggregated`/`global_hash_changed` (đối chiếu với `after_hash != before_hash`), từ chối cột/trường thừa trong CSV và bật `allow_nan=False` khi ghi JSON.
- **P1-02 (`src/w09_a3/before_after_metrics.py`):** Khóa chặt `Comparability Gate` — chặn `global_model_hash=None`, `dataset_scope` rỗng/khoảng trắng, `seed` kiểu `None`/`bool`, lệch `ledger_backend` giữa summary và từng run, đối chiếu baseline hash với `models_audited`, và xác minh `defense_mode` thực tế khớp đặc tả từng cặp đối chứng.
- **P1-03 (`src/w09_a3/before_after_metrics.py`):** Siết kiểm định ngữ nghĩa JSONL — chặn khoảng trắng ở `submission_role`, đối chiếu `round_id` với JSON run, kiểm tra bất biến `(accepted, status_code, rejection_layer)`, đối chiếu tập `reject_codes`, kiểm tra tương thích `submission_role` với `scenario_group`/`scenario_id` và chặn trùng danh tính sự kiện bất thường trong khi vẫn bảo toàn các ca replay hợp lệ của W09-A2.
- **P1-04 & P2-03 (`src/w09_a3/reporting.py`, `before_after_metrics.py`):** Sinh kết luận Markdown hoàn toàn theo dữ liệu thực tế (tách rõ chưa đủ bằng chứng / chặn một phần / giảm thay vì cứu khi delta âm, ghi rõ đánh đổi `ΔBenign FPR`, đồng bộ kích thước probe từ provenance, nêu chính xác các lớp baseline `FNR = 0.0` vs khác `0` theo từng mô hình).
- **P1-05 (`src/w09_a3/visualization.py`):** Không vẽ dữ liệu thiếu/`None`/`PENDING` thành cột `0.0%` (hiển thị `N/A` hoặc thông báo rõ), giữ toàn bộ danh sách mô hình đầu vào, lấy nhãn tập đánh giá động từ `dataset_scope`, chọn mô hình động ở Fig 3(b) và chỉnh tiêu đề đúng trục `Within-Round Attack ΔFNR`.
- **P2-04 & P2-05 (`scripts/w09_a3/`, `tests/w09_a3/`, `docs/w09_a3/`, `reports/a3/week09/`):** Chặn `--refresh-checksums-only` trên thư mục trống/thiếu output (exit `2`), xác minh chính xác `23/23` tệp trong kiểm thử manifest chính thức, escape công thức trị tuyệt đối trong bảng `W09_A3_METRICS_SPEC.md`, đồng bộ đủ 11 PR mở trong `W09_A3_EVIDENCE_INDEX.md` và bổ sung regression test cho toàn bộ 5 P1 + 5 P2.

## v1.1.0 — 29/12/2026 (Hardening sau kiểm tra chéo A2)
- **Fail-closed chéo CSV–JSON–JSONL (`src/w09_a3/before_after_metrics.py`):** Bổ sung kiểm tra nhất quán nội bộ `delta_accuracy`, `delta_macro_f1`, `delta_benign_fpr`, `delta_fnr_*` giữa CSV và JSON, đối chiếu metadata (`model_id`, `model_version`, `scenario_group`, `defense_mode`, `ledger_backend`, `round_status`, `total_samples_aggregated`, `global_hash_changed`), chặn sự kiện thừa ngoài CSV (`EXTRA_AUDIT_EVENTS_FOR_UNKNOWN_RUN`), chặn `submission_role` lạ (`UNKNOWN_SUBMISSION_ROLE`) và đối chiếu `quarantined_submissions`.
- **Sinh báo cáo động & an toàn `None` (`src/w09_a3/reporting.py`):** Bảo vệ `value=None` qua `_fmt_rate_pct()` (không còn crash `TypeError` khi mẫu số `0`), loại bỏ toàn bộ số liệu viết cứng ở tiêu đề và mục 5 kết luận, làm rõ cơ chế đăng ký hash qua gateway lên sổ cái.
- **Bảo vệ biểu đồ (`src/w09_a3/visualization.py`):** Khắc phục lỗi lệch kích thước trục khi thiếu cặp counterfactual (`PENDING_SCENARIO_PAIR`) và sinh động tổng số sự kiện audit trên tiêu đề Fig 3.
- **Chuẩn hóa Ruff đa phiên bản (`0.12.0` & `0.17.6`):** Sắp xếp `import` và `__all__` trong `src/w09_a3/__init__.py` (`I001`, `RUF022`), loại bỏ toàn bộ `# noqa: E402` thừa (`RUF100`) mà vẫn bảo đảm chạy CLI trực tiếp không cần `PYTHONPATH`.
- **Kiểm thử hồi quy & đối chiếu `main` (`ad56598`):** Bổ sung `4` bộ kiểm thử fault-injection (`11/11` ca `tests/w09_a3`, `93/93` liên tuần A3 W06–W09, `116/116` kèm W09-A2), bảo toàn nguyên vẹn 100% số liệu thực nghiệm và làm mới `results/w09_a3/SHA256SUMS.txt`.

## v1.0.0 — 28/12/2026
- Khởi tạo nhánh `feature/P3-W09-A3-before-after-metrics` từ `origin/main` (`ff9be2b`), giữ tách biệt hoàn toàn với `SGOD-Group6-IDS` nguyên thủy.
- Triển khai `src/w09_a3/` (`before_after_metrics.py`, `visualization.py`, `reporting.py`) tái sử dụng nguyên thủy hàm tính `HMDR/FRR/RRR/Overhead` từ `src/w08_a3/security_metrics.py`.
- Xây dựng CLI `scripts/w09_a3/run_w09_a3_before_after.py` hỗ trợ `--w09-a2-root`, `--out-root` và `--refresh-checksums-only`, trả về exit code chuẩn (`0/2/3`).
- Thực thi phân tích thực tế trên 28 lượt chạy thật (`MLP 23f` & `1D-CNN 23f`, 14 kịch bản) và 92 sự kiện verify từ nhánh `W09-A2` (`feature/P3-W09-A2-tampered-fl-run`, commit `70120c5`).
- Xuất đủ CSV, JSON, 3 biểu đồ PNG (`fig1`, `fig2`, `fig3` đã kiểm tra trực quan không chồng chữ), bộ báo cáo W09-A3 và `results/w09_a3/SHA256SUMS.txt`.
- Triển khai bộ kiểm thử `tests/w09_a3/test_w09_a3_before_after_metrics.py` (`FIXTURE_ONLY` cô lập + kiểm tra checksum artifact thật).
