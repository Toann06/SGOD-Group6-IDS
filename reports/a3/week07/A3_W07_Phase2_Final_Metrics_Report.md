# SGOD-P2-W07-A3 — BÁO CÁO ĐỊNH LƯỢNG CUỐI GIAI ĐOẠN 2 VÀ HỘI TỤ HỌC LIÊN KẾT (PHASE 2 FINAL METRICS)

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P2-W07-A3` *(Giai đoạn 2 – Tuần 7, hạn bàn giao `27/12/2026`)* |
| **Owner** | **A3 — Nguyễn Thị Trúc Ngân** |
| **Nhánh Git** | `feature/P2-W07-A3-phase2-final-metrics` *(tách từ `main` `d7d2acf`)* |
| **Quy chuẩn thống kê** | Độ lệch chuẩn mẫu **`ddof = 1`** · Tách biệt `observed` và `synthetic` · Không nội suy dữ liệu thiếu |
| **Trạng thái hiện tại (`18/12/2026`)** | **`PARTIAL_PENDING_W06_AND_B3_C2_FL_LOGS`** *(Đã hoàn thiện bộ parser log FL wide/long, bảng tổng hợp tổng thể & per-class từ nền `W05/W06-A3` (`commit 806e4d8`: `W06-A2` vẫn `BLOCKED`); chờ `.npz` `W06` ngày `23–24/12` và FL logs `3 rounds` `IID vs Non-IID` từ `B3/C2` ngày `25–26/12`)* |

---

## 1. Tổng quan Nguồn Dữ liệu và Trạng thái Phụ thuộc (`18/12/2026`)

| Thành phần đầu vào | Nguồn kiểm tra thực tế (`18/12/2026`) | Trạng thái | Tác động tới Báo cáo GD2 |
|---|---|---|---|
| **Baseline `CFG-0` (`MLPBaseline` W04–W05)** | `results/w05_a3/{metrics_v1,three_seed_summary}.json` (`15.002` mẫu Test HCRL thật) | **`OBSERVED_VERIFIED`** | Đủ `1/1` lượt `18f` (`s42`) và `3/3` seeds `[42, 43, 44]` cho `23f` & `22f`. |
| **Kế thừa `W06-A3` (`1D-CNN / LSTM`)** | Nhánh `feature/P2-W06-A3-model-comparison-charts` (`commit 806e4d8`) xác nhận `MLPBaseline W05` `6/6` lượt `observed`; `.npz` `W06-A2` chưa có (`23/12`) | **`BLOCKED_WAITING_W06_A2_NPZ`** | Chưa hợp nhất số liệu `1D-CNN / LSTM` vào bảng cuối GD2; không suy diễn thay thế. |
| **Nhật ký hội tụ FL `3 rounds` (`IID vs Non-IID`)** | Đã rà `outputs/w05_b3/real_run/README.md` và `results/` trên kho chung: **chưa có** log FL nhiều vòng (`B3/C2` dự kiến `25–26/12/2026`) | **`PENDING_B3_C2_FL_LOGS`** | Phần bảng và đồ thị hội tụ `3 rounds` giữ `PENDING`, tuyệt đối không tự dựng log FL giả. |

---

## 2. Tổng hợp Chỉ số Tổng thể (`CFG-0` Tập trung — `observed`, `ddof = 1`)

Tất cả số liệu dưới đây đo trực tiếp trên cùng `15.002` mẫu Kiểm thử HCRL thật (`normal`: `12.347`, `dos`: `606`, `fuzzy`: `192`, `gear`: `978`, `rpm`: `879`):

| Cấu hình / Mô hình | Hồ sơ | Seeds | `Accuracy` | `Precision (Macro)` | `Recall (Macro)` | `Macro-F1` | `Benign FPR` | `Attack AUC` | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CFG-0 MLPBaseline` (W04 ref) | `hcrl_frame_18` (`18f`) | `1/3` (`42`) | `0.994067` | `0.957604` | `0.990355` | `0.972996` | `0.006560` | `0.999601` | `PARTIAL (1/3 seeds)` |
| `CFG-0 MLPBaseline` (W05) | `b2_baseline_a_23` (`23f`) | `3/3` `[42..44]` | `0.987313 ± 0.001869` | `0.908457 ± 0.011746` | `0.996917 ± 0.000454` | `0.945071 ± 0.008299` | `0.015415 ± 0.002271` | `0.999240 ± 0.000230` | `COMPLETE (3/3 seeds)` |
| `CFG-0 MLPBaseline` (W05) | `b2_baseline_b_22` (`22f`) | `3/3` `[42..44]` | `0.987668 ± 0.001035` | `0.922219 ± 0.016622` | `0.982664 ± 0.007735` | `0.945002 ± 0.007726` | `0.011528 ± 0.003044` | `0.999082 ± 0.000119` | `COMPLETE (3/3 seeds)` |
| `CFG-0 1D-CNN / LSTM` (W06) | `23f` & `22f` | `0/3` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | **`PENDING_W06_A3`** |
| `CFG-A FedAvg` (`IID / Non-IID`) | `PENDING` | `0` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | **`PENDING_B3_C2_FL_LOGS`** |

*(Ghi chú: Giá trị `Precision (Macro)`, `Recall (Macro)` và `Attack AUC` 3-seed tính từ `results/w05_a3/metrics_v1.json`; phần `results/w07_a3/phase2_per_class_attack_metrics.csv` lưu chi tiết từng lớp bên dưới).*

---

## 3. Phân tích Theo Từng Lớp Tấn công (`DoS`, `Fuzzy`, `Gear`, `RPM`) & Lớp `Normal`

Nguồn: `results/w07_a3/phase2_per_class_attack_metrics.csv` (`Mean ± Std`, `ddof = 1` qua `3` seeds `[42, 43, 44]`):

### 3.1. Hồ sơ `b2_baseline_a_23` (`23f`, có `can_id_int`)

| Lớp | `Support` | `Precision (Mean ± Std)` | `Recall (Mean ± Std)` | `F1 (Mean ± Std)` | `FNR (Mean ± Std)` | Nhận xét hành vi |
|---|---:|---:|---:|---:|---:|---|
| **`normal`** | `12.347` | `1.000000 ± 0.000000` | `0.984585 ± 0.002271` | `0.992232 ± 0.001153` | `0.015415 ± 0.002271` | Gồm báo động giả sang `fuzzy` (`FNR normal` = `Benign FPR` `1,54%`) |
| **`dos`** | `606` | `0.922023 ± 0.012691` | **`1.000000 ± 0.000000`** | `0.959400 ± 0.006880` | **`0.000000 ± 0.000000`** | Phát hiện `100%` `DoS`; không bỏ sót ca nào |
| **`fuzzy`** | `192` | `0.657663 ± 0.049274` | **`1.000000 ± 0.000000`** | `0.792781 ± 0.035357` | **`0.000000 ± 0.000000`** | Recall `100%`, nhưng `Precision` thấp (`65,77%`) do một phần frame `normal` nhầm sang `fuzzy` |
| **`gear`** | `978` | `0.962598 ± 0.000000` | **`1.000000 ± 0.000000`** | `0.980943 ± 0.000000` | **`0.000000 ± 0.000000`** | Ổn định tuyệt đối qua cả `3` seeds |
| **`rpm`** | `879` | **`1.000000 ± 0.000000`** | **`1.000000 ± 0.000000`** | **`1.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** | Tách biệt hoàn toàn trên lát cắt `100k` |

### 3.2. Hồ sơ `b2_baseline_b_22` (`22f`, loại cột `can_id_int` trực tiếp)

| Lớp | `Support` | `Precision (Mean ± Std)` | `Recall (Mean ± Std)` | `F1 (Mean ± Std)` | `FNR (Mean ± Std)` | Nhận xét hành vi |
|---|---:|---:|---:|---:|---:|---|
| **`normal`** | `12.347` | `0.996523 ± 0.002047` | `0.988472 ± 0.003044` | `0.992477 ± 0.000646` | `0.011528 ± 0.003044` | Giảm `Benign FPR` xuống `1,15%` so với `23f` |
| **`dos`** | `606` | `0.991363 ± 0.004321` | `0.931793 ± 0.041952` | `0.960264 ± 0.020497` | **`0.068207 ± 0.041952`** | Bỏ cột `can_id_int` làm `FNR DoS` tăng vọt lên `6,82% ± 4,20%` (`dos → normal`) |
| **`fuzzy`** | `192` | `0.658709 ± 0.078282` | `0.993056 ± 0.003007` | `0.790341 ± 0.055667` | `0.006944 ± 0.003007` | `Fuzzy Precision` vẫn là điểm nghẽn chính (`~65,87%`) trên khung đơn MLP |
| **`gear`** | `978` | `0.964501 ± 0.002520` | **`1.000000 ± 0.000000`** | `0.981929 ± 0.001305` | **`0.000000 ± 0.000000`** | Duy trì `0%` FNR |
| **`rpm`** | `879` | **`1.000000 ± 0.000000`** | **`1.000000 ± 0.000000`** | **`1.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** | Duy trì `100%` Precision/Recall |

### 3.3. Diễn giải Khoa học & Hạn chế Dữ liệu/Mô hình
1. **Điểm nghẽn chính của `MLPBaseline` khung đơn (`frame_2d`):** Tỷ lệ `Precision` trên lớp hiếm `fuzzy` (`192` mẫu Test, chỉ `1,28%` tập Test) dừng ở `~65,8%`, kéo `Benign FPR` lên `1,15%–1,54%`. Đây là động lực kỹ thuật để `W06` thử nghiệm kiến trúc chuỗi (`1D-CNN / LSTM` trên `sequence_3d`), phù hợp khuyến nghị `W05-A4-W01` từ `A4`.
2. **Đánh đổi giữa `23f` và `22f`:** `22f` giảm `Benign FPR` (`1,54% → 1,15%`) nhưng làm `FNR DoS` tăng từ `0%` lên `6,82% ± 4,20%`. Ngoài ra, không kết luận `22f` hoàn toàn độc lập `CAN ID` vì 5 đặc trưng thời gian theo nhóm ID vẫn giữ lại theo đặc tả `B2`.
3. **Giới hạn phạm vi tập dữ liệu:** Các số liệu `CFG-0` hiện tại được đo trên lát cắt `100.000` dòng HCRL liên tục (`15.002` mẫu Test). Chưa bao gồm kết quả mô hình chuỗi `W06` và kết quả học liên kết `CFG-A`.

---

## 4. Hội tụ Học Liên kết (`3 Rounds`: `IID` so với `Non-IID`) — **`PENDING_B3_C2_FL_LOGS`**

Bộ parser tại `src/w07_a3/fl_convergence.py` đã sẵn sàng kiểm định 100% các trường bắt buộc:
- `round_id` (`int >= 1`, cấm `bool`), `client_id`, `metric_name`, `metric_value` (hữu hạn), `timestamp`, `model_version`, `condition` (`IID` / `Non-IID`), `source_log`.
- Phát hiện tự động vòng thiếu (`PARTIAL_ROUNDS` vs `COMPLETE_3_ROUNDS`), xuất `fl_convergence_summary.csv`, `fl_convergence_report.json` và vẽ `figures/fl_convergence_<metric>_iid_vs_non_iid.png`.

| Điều kiện FL | Vòng `1` (`Macro-F1`) | Vòng `2` (`Macro-F1`) | Vòng `3` (`Macro-F1`) | Nguồn log (`B3/C2`) | Trạng thái (`18/12`) |
|---|---:|---:|---:|---|---|
| **`CFG-A IID`** | `PENDING` | `PENDING` | `PENDING` | Dự kiến `25–26/12/2026` | **`PENDING_B3_C2_FL_LOGS`** |
| **`CFG-A Non-IID`** | `PENDING` | `PENDING` | `PENDING` | Dự kiến `25–26/12/2026` | **`PENDING_B3_C2_FL_LOGS`** |

*(Nếu trong ngày `25–26/12` chỉ nhận được 1 hoặc 2 vòng, pipeline sẽ xuất biểu đồ theo đúng số vòng thực nhận và gắn trạng thái `PARTIAL_ROUNDS`, không tuyên bố đủ `3 rounds`).*

---

## 5. Artifact Hiện có, Checklist DoD & Kế hoạch Ngày `25–27/12/2026`

- **Artifact đã xuất tại `results/w07_a3/`:** `phase2_overall_metrics.csv`, `phase2_per_class_attack_metrics.csv`, `fl_convergence_summary.csv`, `fl_convergence_report.json`, `phase2_final_summary.json`, `SHA256SUMS.txt` *(bao phủ toàn bộ deliverable thuộc namespace `W07-A3`)*.

| Tiêu chí DoD (`SGOD-P2-W07-A3`) | Trạng thái (`18/12/2026`) | Ghi chú |
|---|---|---|
| Tổng hợp `Accuracy`, `Precision`, `Recall`, `Macro-F1`, `Benign FPR` & `FNR` theo `DoS/Fuzzy/Gear/RPM` (`ddof=1`) | **PASS (nền `CFG-0`)** | Đã xuất từ dữ liệu thật `W05-A3` (`phase2_overall_metrics.csv` & `phase2_per_class_attack_metrics.csv`) |
| Kế thừa kết quả `W06-A3` (`1D-CNN / LSTM`) | **PENDING_W06_A3** | Nhánh `W06-A3` (`806e4d8`) hiện `BLOCKED_WAITING_W06_A2_NPZ` (chờ `23/12`) |
| Parser & validator FL log 3 rounds (`IID` vs `Non-IID`, hỗ trợ cả long & wide CSV/JSON/JSONL) | **PASS** | Đã kiểm chứng cả `COMPLETE_3_ROUNDS` lẫn `PARTIAL_ROUNDS` trên fixture synthetic |
| Thực nghiệm FL convergence `3 rounds` thật từ `B3/C2` | **PENDING_B3_C2_FL_LOGS** | Chờ log thật ngày `25–26/12/2026`; không tự dựng FL log giả |
| Kiểm tra chất lượng (`pytest`, `ruff py310`, `pyrefly`, AST py310, LF, SHA256) | **PASS** | Xác minh sạch trên nhánh `feature/P2-W07-A3-phase2-final-metrics` |
| Mở PR hoàn chỉnh `[P2-W7-A3] Phase 2 Final Metrics & FL Convergence` | **HOLD_UNTIL_26_DEC** | Giữ nhánh sạch cục bộ chờ `W06-A3` + FL logs `B3/C2` trước hạn `27/12/2026` |

- **Bước tiếp theo:**
  1. `23–24/12`: Cập nhật phần đối chứng `1D-CNN / LSTM` từ `W06-A3` (`--w06-results-dir <w06_out>`).
  2. `25–26/12`: Nhận thư mục log FL từ `B3/C2`, chạy `python -B scripts/w07_a3/run_w07_a3_summary.py --fl-logs-dir <duong_dan_log_fl>` để sinh bảng & biểu đồ hội tụ `IID vs Non-IID`, cập nhật báo cáo & mở PR trước hạn `27/12/2026`.
