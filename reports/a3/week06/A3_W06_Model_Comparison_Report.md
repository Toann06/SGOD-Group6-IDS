# SGOD-P2-W06-A3 — BÁO CÁO ĐỐI CHỨNG CÔNG BẰNG `MLPBaseline (W5)` SO VỚI `1D-CNN / LSTM (W6)`

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P2-W06-A3` *(Giai đoạn 2 – Tuần 6, hạn bàn giao `24/12/2026`)* |
| **Owner** | **A3 — Nguyễn Thị Trúc Ngân** |
| **Nhánh Git** | `feature/P2-W06-A3-model-comparison-charts` *(tách từ `main` `d7d2acf`)* |
| **Hợp đồng kiểm định** | Kế thừa `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` từ `src/w05_a3/` · Độ lệch chuẩn mẫu **`ddof = 1`** |
| **Kiểm tra đầu vào lúc `18/12/2026`** | Đã rà soát toàn bộ `origin` trên GitHub và kho local `SGOD-Group6-IDS`: **chưa có** tệp `.npz` hoặc checkpoint nào của `W06-A2` (`1D-CNN` / `LSTM`, dự kiến giao ngày `23/12/2026`). |
| **Trạng thái hiện tại (`18/12/2026`)** | **`BLOCKED_WAITING_W06_A2_NPZ`** *(Khung đối chứng, kiểm định tương thích, xuất CSV/biểu đồ và số liệu nền thật `6/6` lượt `MLPBaseline W05` đã hoàn tất; phần `1D-CNN/LSTM` giữ `BLOCKED` trung thực, tuyệt đối không tạo số liệu giả)* |

---

## 1. Giao thức Đối chứng Công bằng (`CMP-04` & `CMP-03`)

Mọi lượt chạy đưa vào bảng đối chứng `W06-A3` phải vượt qua đồng thời 6 cổng kiểm định tại `src/w06_a3/model_comparison.py`:
1. **Cùng tập Kiểm thử khóa cứng (`require_comparable = True`):** Khớp 100% `sample_ids_sha256` (`15.002` mẫu thật HCRL), `y_true_sha256`, `dataset_split = "test"` và `task_mode = "multiclass"`.
2. **Đóng băng checkpoint (`checkpoint_frozen = True`):** Mọi checkpoint bàn giao bắt buộc có `checkpoint_frozen === True` (kiểu `bool` nghiêm ngặt) và khớp `checkpoint_sha256` trước khi chấm Test.
3. **Định danh mô hình, hạt giống, hồ sơ & `scaler_stats`:** Xác minh `model_id`, `seed`, `feature_profile` và bắt buộc `scaler_policy == "train_only_standard_scaler"` kèm `scaler_stats` hữu hạn, `std > 0`, đúng `23` hoặc `22` chiều trên hồ sơ `23f/22f` (`model_interface.md v1.0` §7.3).
4. **Thống nhất thống kê (`ddof = 1`):** Báo cáo `Mean ± Std` tính độ lệch chuẩn mẫu với `ddof = 1`; cấm trộn dữ liệu `observed` và `synthetic`.
5. **Tách biệt đánh giá `23f` so với `22f`:** Đối chứng ghép cặp từng seed `[42, 43, 44]` trong cùng hồ sơ trước khi so sánh chéo.
6. **Trung thực dữ liệu thiếu:** Khi `results/w06_a2/` chưa có `.npz` dự đoán của `1D-CNN` / `LSTM`, hệ thống **không** tự suy diễn hay nội suy số liệu mà gắn trạng thái `BLOCKED_WAITING_W06_A2_NPZ`.

---

## 2. Kết quả Nền Thực nghiệm `MLPBaseline (W5)` (`observed`, `15.002` mẫu Test HCRL thật)

Số liệu dưới đây được đánh giá trực tiếp qua `scripts/w06_a3/run_w06_a3_comparison.py` từ `6/6` tệp `results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz` và `2` best checkpoints đã khóa tại `checkpoints/w05_a2/`:

### 2.1. Bảng tổng hợp `Mean ± Std` (`ddof = 1`, `3/3 seeds`)

| Mô hình | Hồ sơ | `Seeds` (`observed`) | `Accuracy (Mean ± Std)` | `Macro-F1 (Mean ± Std)` | `Weighted-F1 (Mean ± Std)` | `Benign FPR (Mean ± Std)` | `FNR DoS` | `FNR Fuzzy` | Trạng thái |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`MLPBaseline (W05)`** | `b2_baseline_a_23` (`23f`) | `3/3` `[42, 43, 44]` | `0.987313 ± 0.001869` | `0.945071 ± 0.008299` | `0.988072 ± 0.001620` | `0.015415 ± 0.002271` | `0.000000 ± 0.000000` | `0.000000 ± 0.000000` | `EVALUATED_OBSERVED` |
| **`MLPBaseline (W05)`** | `b2_baseline_b_22` (`22f`) | `3/3` `[42, 43, 44]` | `0.987668 ± 0.001035` | `0.945002 ± 0.007726` | `0.988342 ± 0.000707` | `0.011528 ± 0.003044` | `0.068207 ± 0.041952` | `0.006944 ± 0.003007` | `EVALUATED_OBSERVED` |

### 2.2. Kết quả chi tiết từng Seed (`results/w06_a3/model_comparison_per_seed.csv`)

| Run ID | Hồ sơ | Seed | `Accuracy` | `Precision (Macro)` | `Recall (Macro)` | `Macro-F1` | `Benign FPR` | `FNR DoS` | `FNR Fuzzy` | Trạng thái Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W05_MLP_23F_S42` | `b2_baseline_a_23` | `42` | `0.989468` | `0.922019` | `0.997441` | `0.954642` | `0.012797` | `0.000000` | `0.000000` | `VERIFIED_FROZEN_SHA256` |
| `W05_MLP_23F_S43` | `b2_baseline_a_23` | `43` | `0.986335` | `0.901548` | `0.996679` | `0.939884` | `0.016603` | `0.000000` | `0.000000` | `PREDICTIONS_ONLY_NO_CKPT_EXPORTED` |
| `W05_MLP_23F_S44` | `b2_baseline_a_23` | `44` | `0.986135` | `0.901804` | `0.996631` | `0.940687` | `0.016846` | `0.000000` | `0.000000` | `PREDICTIONS_ONLY_NO_CKPT_EXPORTED` |
| `W05_MLP_22F_S42` | `b2_baseline_b_22` | `42` | `0.987602` | `0.912069` | `0.989999` | `0.941725` | `0.013445` | `0.031353` | `0.005208` | `PREDICTIONS_ONLY_NO_CKPT_EXPORTED` |
| `W05_MLP_22F_S43` | `b2_baseline_b_22` | `43` | `0.986668` | `0.913191` | `0.983411` | `0.939454` | `0.013121` | `0.059406` | `0.010417` | `PREDICTIONS_ONLY_NO_CKPT_EXPORTED` |
| `W05_MLP_22F_S44` | `b2_baseline_b_22` | `44` | `0.988735` | `0.941397` | `0.974582` | `0.953827` | `0.008018` | `0.113861` | `0.005208` | `VERIFIED_FROZEN_SHA256` |

> **Lưu ý diễn giải `23f` so với `22f`:** Không kết luận `22f` hoàn toàn độc lập `CAN ID`, vì `b2_baseline_b_22` chỉ loại bỏ trực tiếp cột `can_id_int` trong khi vẫn giữ `5` đặc trưng thời gian tính theo nhóm ID (`inter_arrival_time`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`).

---

## 3. Trạng thái Đối chứng `1D-CNN / LSTM (W6)` (`23f` & `22f`)

| Mô hình ứng viên W6 | Hồ sơ | Tệp kỳ vọng từ `W06-A2` (`23/12/2026`) | `Macro-F1` | `Benign FPR` | Chênh lệch `Δ vs MLPBaseline` | Trạng thái |
|---|---|---|---:|---:|---:|---|
| **`1D-CNN (W06)`** | `b2_baseline_a_23` (`23f`) | `results/w06_a2/predictions_cnn_1d_23f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |
| **`1D-CNN (W06)`** | `b2_baseline_b_22` (`22f`) | `results/w06_a2/predictions_cnn_1d_22f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |
| **`LSTM (W06)`** | `b2_baseline_a_23` (`23f`) | `results/w06_a2/predictions_lstm_23f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |
| **`LSTM (W06)`** | `b2_baseline_b_22` (`22f`) | `results/w06_a2/predictions_lstm_22f_seed{42,43,44}.npz` | `PENDING` | `PENDING` | `PENDING` | **`BLOCKED_WAITING_W06_A2_NPZ`** |

---

## 4. Đầu ra Hiện có, Checklist DoD & Kế hoạch Ngày `23–24/12/2026`

- **Artifact đã sinh tại `results/w06_a3/`:**
  - `model_comparison_per_seed.csv`, `model_comparison_summary.csv`, `model_comparison_report.json`
  - `figures/model_comparison_macro_f1.png`, `figures/model_comparison_benign_fpr.png` *(vẽ phần `MLPBaseline (W05)` thật; tự động vẽ thêm `1D-CNN/LSTM` khi nhận `.npz` ngày `23/12`)*
  - `confusion_matrix/` & `figures/w05_mlp_{23f_s42,22f_s44}_cm_{counts,normalized}.png` (`2` best checkpoints đã xác minh SHA-256)
  - `SHA256SUMS.txt` *(bao phủ toàn bộ deliverable thuộc namespace `W06-A3`)*

| Tiêu chí DoD (`SGOD-P2-W06-A3`) | Trạng thái (`18/12/2026`) | Ghi chú |
|---|---|---|
| Kế thừa `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` | **PASS** | Cài đặt và kiểm thử tại `src/w06_a3/model_comparison.py` |
| Kiểm định `profile`, `seed`, `model_id`, `scaler_stats` & cùng Test set | **PASS** | Đã kiểm chứng âm tính trong `tests/w06_a3/test_w06_a3_comparison.py` |
| Đánh giá `MLPBaseline W5` (`23f`, `22f`) + `ddof=1` + CSV + Chart + CM PNG | **PASS** | `6/6` lượt `observed` thật trên `15.002` mẫu Test |
| So sánh thực tế với `1D-CNN / LSTM (W6)` | **BLOCKED** | Chờ `W06-A2` bàn giao `.npz` 3 seeds ngày `23/12/2026`; không bịa số liệu |
| Chất lượng trước PR (`pytest`, `ruff py310`, `pyrefly`, AST py310, LF, SHA256) | **PASS** | Xác minh đầy đủ trên nhánh `feature/P2-W06-A3-model-comparison-charts` |
| Mở PR hoàn chỉnh `[P2-W6-A3] Model Comparison & Charts` | **HOLD_UNTIL_23_DEC** | Theo quy tắc: giữ nhánh sạch cục bộ chờ `.npz` ngày `23/12` để xuất bản đủ rồi mới mở PR trước `24/12` |
