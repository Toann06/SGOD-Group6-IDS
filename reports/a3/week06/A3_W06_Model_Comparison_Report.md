# SGOD-P2-W06-A3 — BÁO CÁO ĐỐI CHỨNG CÔNG BẰNG `MLPBaseline (W5)` SO VỚI `1D-CNN / LSTM (W6)`

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P2-W06-A3` *(Giai đoạn 2 – Tuần 6, hạn bàn giao `24/12/2026`)* |
| **Owner** | **A3 — Nguyễn Thị Trúc Ngân** |
| **Nhánh Git** | `feature/P2-W06-A3-model-comparison-charts` *(tách từ `main` `d7d2acf`)* |
| **Hợp đồng kiểm định** | Kế thừa `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` từ `src/w05_a3/` · Độ lệch chuẩn mẫu **`ddof = 1`** |
| **Trạng thái hiện tại (`17/12/2026`)** | **`BLOCKED_WAITING_W06_A2_NPZ`** *(Khung đối chứng, kiểm định tương thích, xuất CSV/biểu đồ và số liệu nền thật `6/6` lượt `MLPBaseline W05` đã sẵn sàng; chờ `W06-A2` bàn giao `.npz` 3 seeds `1D-CNN/LSTM` vào `23/12/2026`)* |

---

## 1. Giao thức Đối chứng Công bằng (`CMP-04` & `CMP-03`)

Mọi lượt chạy đưa vào bảng đối chứng `W06-A3` phải vượt qua đồng thời 5 cổng kiểm định tại `src/w06_a3/model_comparison.py`:
1. **Cùng tập Kiểm thử khóa cứng (`require_comparable = True`):** Khớp 100% `sample_ids_sha256` (`15.002` mẫu thật HCRL), `y_true_sha256`, `dataset_split = "test"` và `task_mode = "multiclass"`.
2. **Đóng băng checkpoint (`checkpoint_frozen = True`):** Mọi checkpoint bàn giao bắt buộc có `checkpoint_frozen === True` (kiểu `bool` nghiêm ngặt) và khớp `checkpoint_sha256` trước khi chấm Test.
3. **Định danh mô hình & hồ sơ (`model_id`, `feature_profile`, `seed`):** Cấm so sánh chéo khác hồ sơ (`23f` vs `22f` phải đánh giá tách nhóm và đối chứng ghép cặp đúng seed `[42, 43, 44]`).
4. **Thống nhất thống kê (`ddof = 1`):** Báo cáo `Mean ± Std` tính độ lệch chuẩn mẫu với `ddof = 1`; cấm trộn dữ liệu `observed` và `synthetic`.
5. **Trung thực dữ liệu thiếu:** Khi `results/w06_a2/` chưa có `.npz` dự đoán của `1D-CNN` / `LSTM`, hệ thống **không** tự suy diễn hay nội suy số liệu mà ghi rõ trạng thái `BLOCKED_WAITING_W06_A2_NPZ`.

---

## 2. Kết quả Nền Thực nghiệm `MLPBaseline (W5)` (`observed`, `15.002` mẫu Test HCRL thật)

Số liệu dưới đây được đánh giá lại trực tiếp qua `scripts/w06_a3/run_w06_a3_comparison.py` từ `6/6` tệp `results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz` và `2` best checkpoints đã khóa tại `checkpoints/w05_a2/`:

| Mô hình | Hồ sơ | `Seeds` (`observed`) | `Accuracy (Mean ± Std)` | `Macro-F1 (Mean ± Std)` | `Weighted-F1 (Mean ± Std)` | `Benign FPR (Mean ± Std)` | `FNR DoS` | `FNR Fuzzy` | Trạng thái |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`MLPBaseline (W05)`** | `b2_baseline_a_23` (`23f`) | `3/3` `[42, 43, 44]` | `0.987313 ± 0.001869` | `0.945071 ± 0.008299` | `0.988072 ± 0.001620` | `0.015415 ± 0.002271` | `0.000000 ± 0.000000` | `0.000000 ± 0.000000` | `EVALUATED_OBSERVED` |
| **`MLPBaseline (W05)`** | `b2_baseline_b_22` (`22f`) | `3/3` `[42, 43, 44]` | `0.987668 ± 0.001035` | `0.945002 ± 0.007726` | `0.988342 ± 0.000707` | `0.011528 ± 0.003044` | `0.068207 ± 0.041952` | `0.006944 ± 0.003007` | `EVALUATED_OBSERVED` |

> **Lưu ý diễn giải `23f` so với `22f`:** Không kết luận `22f` hoàn toàn độc lập `CAN ID`, vì `b2_baseline_b_22` chỉ loại bỏ trực tiếp cột `can_id_int` trong khi vẫn giữ các đặc trưng thời gian tính theo nhóm ID (`inter_arrival_time`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`).

---

## 3. Trạng thái Đối chứng `1D-CNN / LSTM (W6)` (`23f` & `22f`)

| Mô hình ứng viên W6 | Hồ sơ | Tệp kỳ vọng từ `W06-A2` (`23/12/2026`) | `Macro-F1` | `Benign FPR` | Chênh lệch `Δ vs MLPBaseline` | Trạng thái |
|---|---|---|---:|---:|---:|---|
| **`1D-CNN (W06)`** | `b2_baseline_a_23` (`23f`) | `results/w06_a2/predictions_cnn_1d_23f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |
| **`1D-CNN (W06)`** | `b2_baseline_b_22` (`22f`) | `results/w06_a2/predictions_cnn_1d_22f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |
| **`LSTM (W06)`** | `b2_baseline_a_23` (`23f`) | `results/w06_a2/predictions_lstm_23f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |
| **`LSTM (W06)`** | `b2_baseline_b_22` (`22f`) | `results/w06_a2/predictions_lstm_22f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |

---

## 4. Đầu ra Hiện có & Bước Tiếp theo Ngày `23–24/12/2026`

- **Artifact đã sinh tại `results/w06_a3/`:**
  - `model_comparison_per_seed.csv`, `model_comparison_summary.csv`, `model_comparison_report.json`
  - `figures/model_comparison_macro_f1.png`, `figures/model_comparison_benign_fpr.png` *(hiện mới vẽ `MLPBaseline (W05)` thật; sẽ tự động thêm cột `1D-CNN / LSTM` ngay khi nhận `.npz` ngày `23/12`)*
  - `confusion_matrix/` & `figures/w05_mlp_*_cm_{counts,normalized}.png` (`2` best checkpoints đã xác minh SHA-256)
  - `SHA256SUMS.txt`
- **Hành động khi đến mốc `23/12/2026`:** Khi `W06-A2` bàn giao `.npz` + checkpoints `1D-CNN/LSTM` 3 seeds, chạy lại `python -B scripts/w06_a3/run_w06_a3_comparison.py` để tự động cập nhật đủ bảng `Mean ± Std`, delta ghép cặp, biểu đồ so sánh và cập nhật báo cáo trước hạn `24/12/2026`. Nếu `W06-A2` trễ quá `23/12`, giữ nguyên trạng thái `BLOCKED` và báo ngay A2/Team Lead.
