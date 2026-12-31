# ĐẶC TẢ CHỈ SỐ BEFORE–AFTER METRICS (`SGOD-P3-W09-A3` · `REQ-09`)

Tài liệu này quy định định nghĩa, công thức, đầu vào/đầu ra, đơn vị, xử lý chia cho 0, điều kiện so sánh công bằng và phương pháp kiểm chứng cho toàn bộ các chỉ số triển khai trong `src/w09_a3/before_after_metrics.py`.

---

## 1. Điều kiện So sánh Công bằng (Comparability Gate)

Mọi phép đối chứng **Before vs After** chỉ được tính toán khi hàm `assert_comparable_runs()` xác nhận hai trạng thái chia sẻ cùng bất biến sau:
- Cùng `model_label`, `model_id` và `model_version` (`mlp_23f / mlp_baseline / 1.0.0` hoặc `cnn1d_23f / cnn1d_seq / 2.0.0`).
- Cùng `before.global_model_hash` (`033a4e57...` cho MLP 23f; `dc8c2f22...` cho 1D-CNN 23f — chứng minh xuất phát từ cùng checkpoint đóng băng).
- Cùng `ledger_backend`, `dataset_scope` (`15,002` mẫu Test khóa thuộc `HCRL Car-Hacking 100k C1 purged temporal split`) và `seed` (`42`).
- Cùng `round_id`. Nếu có `models_audited`, mỗi model trong `runs` phải khớp đúng một bản ghi theo label, ID, phiên bản và hash ban đầu.
- Nếu bất kỳ trường nào khác biệt → ném ngoại lệ `ComparabilityError`, dừng pipeline với mã thoát `3`.

---

## 2. Danh mục 5 Nhóm Chỉ số Chính thức (`W09-BA-01` → `W09-BA-05`)

| Mã chỉ số | Tên & Ý nghĩa | Công thức toán học | Đầu vào / Nguồn | Đơn vị | Quy tắc thiếu dữ liệu / Chia cho 0 | Cách kiểm tra |
|---|---|---|---|---|---|---|
| **`W09-BA-01`** | **Within-Round Shift** (`Accuracy`, `Macro-F1`, `Benign FPR`) — Đo mức dịch chuyển chất lượng IDS sau 1 vòng `FedAvg` từ trạng thái khởi đầu `W_{t-1}` (`Before`) sang `W_t` (`After`) | `ΔM = M_after_round - M_before_round`; `Rel%(M) = ((M_after - M_before) / abs(M_before)) × 100` | `w09_a2_fl_integrity_matrix.csv` & `w09_a2_fl_integrity_summary.json` | Tỷ lệ `[0, 1]`, delta `[-1, 1]` (pp) & `%` | `Rel%` trả về `(None, "N/A_ZERO_BASELINE")` nếu `abs(M_before) <= 1e-12`; không chia cho `0`. | `test_division_by_zero_and_boundary_values`, đối chiếu chéo CSV vs JSON (`tol = 1e-5`). |
| **`W09-BA-02`** | **Per-Class Attack FNR Shift** (`normal`, `dos`, `fuzzy`, `gear`, `rpm`) — Đo tỷ lệ bỏ sót tấn công từng lớp trước và sau 1 vòng FL | `ΔFNR(c) = FNR_after(c) - FNR_before(c)` | `before.per_class_fnr[c]`, `after.per_class_fnr[c]` trong JSON W09-A2 | Tỷ lệ `[0, 1]` & điểm phần trăm (pp) | Nếu lớp không có mẫu (`None`) → giữ `None`; nếu `FNR_before(c) == 0.0` → không tính `%` tương đối (`N/A_ZERO_BASELINE`). | Kiểm định giá trị trong `[0, 1]` & kiểm tra không phát sinh `ZeroDivisionError`. |
| **`W09-BA-03`** | **Counterfactual Defense Rescue** — Đo lường hiệu quả trực tiếp của lớp bảo vệ (`L1` so với `no_verify` ở lỗi đường truyền; `L1+L2+L3` so với `L1-only` ở đầu độc hợp lệ hash) | `Gain_F1 = F1_after(defended) - F1_after(undefended)`; `Reduction_FPR = FPR_after(undefended) - FPR_after(defended)` | Các cặp `COUNTERFACTUAL_DEFENSE_PAIRS` (`CF-INTACT-RETENTION`, `CF-TRANSIT-LSB`, `CF-TRANSIT-EXP`, `CF-POISON-SIGNFLIP`, `CF-POISON-HEAD`) | Điểm phần trăm (pp) & tỷ lệ delta | Thiếu một trong hai kịch bản của cặp → giữ `status = "PENDING_SCENARIO_PAIR"`. | `test_comparability_gate_blocks_incompatible_before_after_pairs`. |
| **`W09-BA-04`** | **Security Gate Rates** (`HMDR`, `FRR`, `RRR`, `L1-Poison Detection`, `L1+L2+L3 Quarantine Rate`) | Kế thừa trực tiếp `compute_hash_mismatch_detection_rate`, `compute_false_rejection_rate`, `compute_replay_rejection_rate` trong `src/w08_a3/security_metrics.py` | `w09_a2_verify_audit_log.jsonl` (`92` sự kiện verify) | Tỷ lệ `[0, 1]` & `%` | Khi mẫu số bằng `0` → trả `value=None` và `NOT_APPLICABLE_NO_*` (kế thừa từ W08-A3). | Đối chiếu 1-to-1 tổng số `accepted/rejected` trên JSONL khớp bảng CSV. |
| **`W09-BA-05`** | **3-Layer Latency & Bandwidth Overhead** (`CFG-B vs CFG-A`, tương ứng `SEC-M05`) | Kế thừa `compute_overhead_summary()` từ `src/w08_a3/security_metrics.py` | Nhật ký đo thời gian `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`, `bytes_tx/rx` (chờ W09/W10 C2/C3/C4) | `ms`, `ratio`, `bytes` | Trả về `status = "PENDING_CFG_B_ONLINE_TELEMETRY"` khi vắng log đo thực tế, **tuyệt đối không giả lập ms/bytes**. | Kiểm tra `res["overhead_cfg_b_vs_cfg_a"]["status"] == "PENDING_CFG_B_ONLINE_TELEMETRY"`. |

---

## 3. Chính sách ngưỡng đánh giá (`Threshold Policy`)

Toàn bộ kết quả đều gắn cờ `threshold_policy = "PENDING_MENTOR"`. Việc phân loại hiệu quả trong báo cáo W09-A3 dựa trên đối chiếu **trước vs sau** thực nghiệm và khớp kỳ vọng hợp đồng (`ACCEPT_UPDATE`, `WEIGHTS_HASH_MISMATCH`, `NONCE_REUSE`, `QUARANTINE_SUSPECTED_POISONING`), không tự ý phê duyệt ngưỡng `PASS/FAIL` thay Mentor hoặc A1/A4.

## 4. Kiểm tra bổ sung trong v1.2.1

- Với lớp Normal có mẫu, `abs(FNR_normal - benign_fpr) <= 1e-5` ở cả hai thời điểm.
- Hai kịch bản intact có ba lượt gửi trung thực. Các kịch bản còn lại có hai lượt trung thực và mỗi vai trò tấn công dự kiến xuất hiện đúng một lần. Replay và metadata được kiểm riêng. Một sự kiện có thể lặp lại update ID theo kịch bản replay.
- Khi mẫu số bằng 0, kết luận thiếu bằng chứng chỉ áp dụng cho nhóm đó. Dữ liệu probe và số vòng lấy từ summary và các lượt quan sát.
