# SGOD-P2-W06-A3 — BÁO CÁO ĐỐI CHỨNG CÔNG BẰNG `MLPBaseline (W5)` SO VỚI `1D-CNN / LSTM (W6)`

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P2-W06-A3` *(Giai đoạn 2 – Tuần 6, hạn bàn giao `24/12/2026`)* |
| **Owner** | **A3 — Nguyễn Thị Trúc Ngân** |
| **Nhánh Git** | `feature/P2-W06-A3-model-comparison-charts` *(tách từ `main` `d7d2acf`)* |
| **Hợp đồng kiểm định** | Kế thừa `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` từ `src/w05_a3/` · Độ lệch chuẩn mẫu **`ddof = 1`** |
| **Nguồn dữ liệu `observed` đã kiểm chứng (`20/12/2026`)** | - **Nền W05 (`MLPBaseline`):** `6` tệp `results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz` + `2` best checkpoints `checkpoints/w05_a2/` (`main`).<br>- **Ứng viên W06 (`1D-CNN` & `LSTM`):** `12` tệp `results/w06_a2/predictions_{cnn1d,lstm}_{23f,22f}_seed{42,43,44}.npz` + `4` best frozen checkpoints `checkpoints/w06_a2/` từ nhánh `origin/feature/P2-W06-A2-cnn-lstm-tuning` (`261f1e9`, `SHA256SUMS 31/31 OK`). |
| **Trạng thái hiện tại (`20/12/2026`)** | **`COMPLETE` (`18/18` lượt chạy `observed` trên cùng `15.002` mẫu Test HCRL)** *(Lưu ý tích hợp Git: `W06-A2` `261f1e9` đang ở nhánh remote riêng, chưa merge vào `main`; khi chạy cần truyền `--w06-a2-root <checkout_w06_a2>` để giữ nguyên cách ly namespace)* |

---

## 1. Giao thức Đối chứng Công bằng (`CMP-04` & `CMP-03`)

Mọi lượt chạy (`6` lượt `MLPBaseline W05` + `6` lượt `1D-CNN W06` + `6` lượt `LSTM W06`) đều vượt qua đồng thời 6 cổng kiểm định tại `src/w06_a3/model_comparison.py`:
1. **Cùng tập Kiểm thử khóa cứng (`require_comparable = True`):** Khớp 100% `sample_ids_sha256` (`15.002` mẫu thật HCRL: `12.347` `normal`, `606` `dos`, `192` `fuzzy`, `978` `gear`, `879` `rpm`), `y_true_sha256`, `dataset_split = "test"`, `task_mode = "multiclass"`, và `split_manifest_sha256 = 68e21aa...619`.
2. **Đóng băng checkpoint (`checkpoint_frozen = True`):** Toàn bộ `6` best checkpoints (`mlp_{23f,22f}_best`, `cnn1d_{23f,22f}_best`, `lstm_{23f,22f}_best`) đều có `checkpoint_frozen === True` (kiểu `bool`) và khớp `checkpoint_sha256` (`VERIFIED_FROZEN_SHA256`). *(Lưu ý: cả W05-A2 và W06-A2 đều chỉ xuất `.pt`/`.meta.json` đóng băng cho `best_seed` của từng cặp mô hình × hồ sơ: `MLP 23f -> S42`, `MLP 22f -> S44`, `1D-CNN 23f/22f -> S43`, `LSTM 23f/22f -> S44`; các seed còn lại được xác thực ở mức `.npz` `y_true_and_sample_ids_verified`.)*
3. **Định danh mô hình, hạt giống, hồ sơ & `scaler_stats`:** Xác minh `model_id` (`mlp_baseline`, `cnn1d_seq`, `lstm_seq`), `seed`, `feature_profile`, và `scaler_policy` hợp lệ (`train_only_standard_scaler` cho W05 và `train_only_log1p_clip_standard_scaler` cho W06) kèm `scaler_stats` hữu hạn, `std > 0`, đúng `23` hoặc `22` chiều.
4. **Thống nhất thống kê (`ddof = 1`):** Mọi bảng `Mean ± Std` và delta ghép cặp dùng độ lệch chuẩn mẫu `ddof = 1`. Không trộn fixture `SYNTHETIC` trong `tests/` vào kết quả thực nghiệm.
5. **Tách biệt đánh giá `23f` so với `22f`:** Đối chứng ghép cặp từng seed `[42, 43, 44]` trong cùng hồ sơ trước khi so sánh chéo.
6. **Trung thực dữ liệu & phạm vi:** Không thay đổi nhãn hoặc kết quả gốc; chỉ tính trực tiếp từ `y_true`, `y_pred`, `y_prob` trong các tệp `.npz` thật.

---

## 2. Kết quả Tổng hợp `Mean ± Std` (`ddof = 1`, `3/3 seeds` mỗi cấu hình)

Bảng tổng hợp trích xuất từ `results/w06_a3/model_comparison_summary.csv` trên cùng `15.002` mẫu Test HCRL (`observed`):

### 2.1. Chỉ số hiệu năng tổng thể (`23f` & `22f`)

| Mô hình | Hồ sơ | `Seeds` | `Accuracy (Mean ± Std)` | `Precision Macro (Mean ± Std)` | `Recall Macro (Mean ± Std)` | `Macro-F1 (Mean ± Std)` | `Weighted-F1 (Mean ± Std)` | `Benign FPR (Mean ± Std)` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `MLPBaseline (W05)` | `23f` | `3/3` | `0.987313 ± 0.001869` | `0.908457 ± 0.011746` | `0.996917 ± 0.000454` | `0.945071 ± 0.008299` | `0.988072 ± 0.001620` | `0.015415 ± 0.002271` |
| **`1D-CNN (W06)`** | **`23f`** | **`3/3`** | **`0.994690 ± 0.000252`** | `0.965730 ± 0.001596` | `0.993484 ± 0.000623` | **`0.978433 ± 0.001234`** | **`0.994776 ± 0.000240`** | `0.004347 ± 0.000204` |
| `LSTM (W06)` | `23f` | `3/3` | `0.993001 ± 0.002423` | `0.963047 ± 0.024471` | `0.987430 ± 0.002061` | `0.973201 ± 0.014028` | `0.993152 ± 0.002217` | **`0.004212 ± 0.003443`** |
| `MLPBaseline (W05)` | `22f` | `3/3` | `0.987668 ± 0.001035` | `0.922219 ± 0.016618` | `0.982664 ± 0.007735` | `0.945002 ± 0.007726` | `0.988342 ± 0.000707` | `0.011528 ± 0.003044` |
| `1D-CNN (W06)` | `22f` | `3/3` | `0.992090 ± 0.001110` | **`0.963989 ± 0.007242`** | `0.985195 ± 0.005387` | `0.973386 ± 0.001661` | `0.992158 ± 0.001177` | `0.004724 ± 0.000689` |
| **`LSTM (W06)`** | **`22f`** | **`3/3`** | **`0.993090 ± 0.001200`** | `0.963331 ± 0.002942` | **`0.987110 ± 0.005819`** | **`0.973912 ± 0.002528`** | **`0.993168 ± 0.001213`** | **`0.004293 ± 0.001199`** |

### 2.2. Tỷ lệ bỏ sót từng lớp tấn công (`FNR = 1 - Recall`, `Mean ± Std`, `ddof = 1`)

| Mô hình | Hồ sơ | `FNR DoS (Mean ± Std)` | `FNR Fuzzy (Mean ± Std)` | `FNR Gear (Mean ± Std)` | `FNR RPM (Mean ± Std)` |
|---|---|---:|---:|---:|---:|
| `MLPBaseline (W05)` | `23f` | **`0.000000 ± 0.000000`** | `0.000000 ± 0.000000` | **`0.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** |
| `1D-CNN (W06)` | `23f` | `0.001100 ± 0.001905` | `0.000000 ± 0.000000` | `0.014997 ± 0.003287` | `0.012135 ± 0.001738` |
| `LSTM (W06)` | `23f` | `0.007151 ± 0.000953` | `0.000000 ± 0.000000` | `0.034424 ± 0.007537` | `0.017065 ± 0.005213` |
| `MLPBaseline (W05)` | `22f` | `0.068207 ± 0.041952` | `0.006944 ± 0.003007` | **`0.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** |
| `1D-CNN (W06)` | `22f` | `0.013751 ± 0.003435` | **`0.000000 ± 0.000000`** | `0.032038 ± 0.013501` | `0.023512 ± 0.011620` |
| `LSTM (W06)` | `22f` | **`0.012101 ± 0.006870`** | `0.003472 ± 0.003007` | `0.035106 ± 0.012620` | `0.009480 ± 0.009676` |

---

## 3. Đối chứng Ghép cặp (`Candidate - MLPBaseline`, `ddof = 1`, `results/w06_a3/model_comparison_report.json`)

| Cặp đối chứng | Hồ sơ | `ΔAccuracy` | `ΔMacro-F1` | `ΔBenign FPR` | `ΔFNR DoS` | `ΔFNR Fuzzy` | `ΔFNR Gear` | `ΔFNR RPM` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`1D-CNN - MLP`** | `23f` | `+0.007377 ± 0.001775` | **`+0.033362 ± 0.008062`** | **`-0.011069 ± 0.002081`** | `+0.001100 ± 0.001905` | `0.000000 ± 0.000000` | `+0.014997 ± 0.003287` | `+0.012135 ± 0.001738` |
| **`1D-CNN - MLP`** | `22f` | `+0.004422 ± 0.000252` | `+0.028384 ± 0.009194` | `-0.006803 ± 0.003728` | `-0.054455 ± 0.045372` | `-0.006944 ± 0.003007` | `+0.032038 ± 0.013501` | `+0.023512 ± 0.011620` |
| **`LSTM - MLP`** | `23f` | `+0.005688 ± 0.001735` | `+0.028130 ± 0.013115` | `-0.011204 ± 0.003020` | `+0.007151 ± 0.000953` | `0.000000 ± 0.000000` | `+0.034424 ± 0.007537` | `+0.017065 ± 0.005213` |
| **`LSTM - MLP`** | `22f` | `+0.005421 ± 0.001104` | `+0.028910 ± 0.005967` | `-0.007235 ± 0.002841` | **`-0.056106 ± 0.048195`** | `-0.003472 ± 0.003007` | `+0.035106 ± 0.012620` | `+0.009480 ± 0.009676` |

---

## 4. Kết quả Từng Seed (`18/18` lượt `observed`, `results/w06_a3/model_comparison_per_seed.csv`)

| Run ID | Hồ sơ | Seed | `Accuracy` | `Precision (Macro)` | `Recall (Macro)` | `Macro-F1` | `Benign FPR` | `FNR DoS` | `FNR Gear` | `FNR RPM` | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W05_MLP_23F_S42` | `23f` | `42` | `0.989468` | `0.922019` | `0.997441` | `0.954642` | `0.012797` | `0.000000` | `0.000000` | `0.000000` | `VERIFIED_FROZEN_SHA256` |
| `W05_MLP_23F_S43` | `23f` | `43` | `0.986335` | `0.901548` | `0.996679` | `0.939884` | `0.016603` | `0.000000` | `0.000000` | `0.000000` | `PREDICTIONS_ONLY` |
| `W05_MLP_23F_S44` | `23f` | `44` | `0.986135` | `0.901804` | `0.996631` | `0.940687` | `0.016846` | `0.000000` | `0.000000` | `0.000000` | `PREDICTIONS_ONLY` |
| `W05_MLP_22F_S42` | `22f` | `42` | `0.987602` | `0.912069` | `0.989999` | `0.941725` | `0.013445` | `0.031353` | `0.000000` | `0.000000` | `PREDICTIONS_ONLY` |
| `W05_MLP_22F_S43` | `22f` | `43` | `0.986668` | `0.913191` | `0.983411` | `0.939454` | `0.013121` | `0.059406` | `0.000000` | `0.000000` | `PREDICTIONS_ONLY` |
| `W05_MLP_22F_S44` | `22f` | `44` | `0.988735` | `0.941397` | `0.974582` | `0.953827` | `0.008018` | `0.113861` | `0.000000` | `0.000000` | `VERIFIED_FROZEN_SHA256` |
| `W06_CNN1D_23F_S42` | `23f` | `42` | `0.994801` | `0.966567` | `0.993399` | `0.978874` | `0.004131` | `0.000000` | `0.016360` | `0.012514` | `PREDICTIONS_ONLY` |
| `W06_CNN1D_23F_S43` | `23f` | `43` | `0.994867` | `0.966733` | `0.994145` | `0.979384` | `0.004374` | `0.000000` | `0.011247` | `0.013652` | `VERIFIED_FROZEN_SHA256` |
| `W06_CNN1D_23F_S44` | `23f` | `44` | `0.994401` | `0.963889` | `0.992909` | `0.977039` | `0.004536` | `0.003300` | `0.017382` | `0.010239` | `PREDICTIONS_ONLY` |
| `W06_CNN1D_22F_S42` | `22f` | `42` | `0.991734` | `0.968908` | `0.982534` | `0.974902` | `0.004212` | `0.016502` | `0.034765` | `0.031854` | `PREDICTIONS_ONLY` |
| `W06_CNN1D_22F_S43` | `22f` | `43` | `0.991201` | `0.967386` | `0.981657` | `0.973645` | `0.004455` | `0.014851` | `0.043967` | `0.028441` | `VERIFIED_FROZEN_SHA256` |
| `W06_CNN1D_22F_S44` | `22f` | `44` | `0.993334` | `0.955673` | `0.991394` | `0.971610` | `0.005507` | `0.009901` | `0.017382` | `0.010239` | `PREDICTIONS_ONLY` |
| `W06_LSTM_23F_S42` | `23f` | `42` | `0.995067` | `0.971318` | `0.988750` | `0.978991` | `0.002025` | `0.006601` | `0.031697` | `0.015927` | `PREDICTIONS_ONLY` |
| `W06_LSTM_23F_S43` | `23f` | `43` | `0.990335` | `0.935512` | `0.988485` | `0.957206` | `0.008180` | `0.008251` | `0.028630` | `0.012514` | `PREDICTIONS_ONLY` |
| `W06_LSTM_23F_S44` | `23f` | `44` | `0.993601` | `0.982312` | `0.985054` | `0.983408` | `0.002430` | `0.006601` | `0.042945` | `0.022753` | `VERIFIED_FROZEN_SHA256` |
| `W06_LSTM_22F_S42` | `22f` | `42` | `0.991868` | `0.965093` | `0.980390` | `0.971377` | `0.003483` | `0.019802` | `0.049080` | `0.020478` | `PREDICTIONS_ONLY` |
| `W06_LSTM_22F_S43` | `22f` | `43` | `0.993134` | `0.959935` | `0.990481` | `0.973925` | `0.005669` | `0.009901` | `0.024540` | `0.002275` | `PREDICTIONS_ONLY` |
| `W06_LSTM_22F_S44` | `22f` | `44` | `0.994267` | `0.964965` | `0.990458` | `0.976433` | `0.003726` | `0.006601` | `0.031697` | `0.005688` | `VERIFIED_FROZEN_SHA256` |

---

## 5. Diễn giải Khoa học & Giới hạn

1. **`1D-CNN (23f)` cải thiện vượt trội hiệu năng tổng thể & độ ổn định:** `Macro-F1` tăng **`+3,34 điểm phần trăm`** (tương ứng **`+3,53%`** tương đối, `0.945071 → 0.978433`), độ lệch chuẩn giảm **6,7 lần** (`0.008299 → 0.001234`), và **`Benign FPR` giảm 3,55 lần** (`1,54% → 0,43%`) nhờ mô hình hóa cửa sổ `L=16` giúp giảm mạnh nhầm `normal → fuzzy`.
2. **Đánh đổi chi tiết theo từng lớp tấn công (`Gear` / `RPM` so với `Fuzzy` / `DoS`):** Dù `Macro-F1` và `Benign FPR` cải thiện rõ rệt, phân tích độc lập theo lớp của `A3` ghi nhận `1D-CNN` và `LSTM` làm `FNR` trên **`Gear`** (`1,50%–3,51%`) và **`RPM`** (`0,95%–2,35%`) tăng lên so với `0,00%` của `MLPBaseline W05` (do làm dịu trọng số lớp `power=0.5`, `label_smoothing=0.05` và ranh giới đệm cửa sổ chuỗi). Ngược lại trên **`22f`**, `1D-CNN` và `LSTM` cắt **`FNR DoS` giảm ~5,0–5,6 lần** (`6,82% → 1,21%–1,38%`) và khử hoàn toàn `FNR Fuzzy` (`0,00%` ở `1D-CNN`).
3. **Ổn định giữa `1D-CNN` và `LSTM`:** `LSTM (23f)` có biên độ dao động seed khá rộng (`Macro-F1` từ `0.9572` ở `S43` đến `0.9834` ở `S44`, `std = 0.0140`), trong khi `1D-CNN (23f)` ổn định chặt quanh `0.9770–0.9794` (`std = 0.0012`) và nhẹ hơn về số tham số (`25.797` vs `43.653`), phù hợp nhất làm kiến trúc chính cho FL GĐ2 (`W07`).
4. **Lưu ý `23f` so với `22f`:** Không kết luận `22f` hoàn toàn độc lập `CAN ID`, vì `b2_baseline_b_22` chỉ bỏ trực tiếp cột `can_id_int` trong khi vẫn giữ `5` đặc trưng thời gian (gồm `4` đặc trưng tính theo nhóm CAN ID: `inter_arrival_time`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`, cùng `global_iat` tính toàn cục).

---

## 6. Đầu ra Đã Xuất & Checklist Definition of Done (DoD)

- **Bảng số liệu:** `results/w06_a3/model_comparison_summary.csv`, `results/w06_a3/model_comparison_per_seed.csv`, `results/w06_a3/model_comparison_report.json` (`overall_status = "COMPLETE"`).
- **Biểu đồ so sánh & Confusion Matrix PNG (`results/w06_a3/figures/` & `confusion_matrix/`):**
  - `figures/model_comparison_macro_f1.png`, `figures/model_comparison_benign_fpr.png`
  - `6` cặp Confusion Matrix (CSV/JSON + Counts PNG + Normalized PNG): `w05_mlp_{23f_s42,22f_s44}`, `w06_cnn1d_{23f_s43,22f_s43}`, `w06_lstm_{23f_s44,22f_s44}`.
- **Checksum toàn vẹn:** `results/w06_a3/SHA256SUMS.txt`.

| Tiêu chí DoD (`SGOD-P2-W06-A3`) | Trạng thái (`20/12/2026`) | Ghi chú |
|---|---|---|
| Kế thừa `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` | **PASS** | `src/w06_a3/model_comparison.py` |
| Kiểm định `profile`, `seed`, `model_id`, `scaler_policy`, `scaler_stats`, `task_mode`, `split_manifest_sha256` & cùng Test set | **PASS** | `10/10` tests PASSED trong `tests/w06_a3/test_w06_a3_comparison.py` |
| Nhận & xác minh `12/12` `.npz` + `4/4` best checkpoints đóng băng từ `W06-A2` (`261f1e9`) | **PASS** | `15.002` mẫu Test khớp `100%` `sample_ids` & `y_true` với `W05-A2` |
| Xuất CSV tổng hợp (`ddof=1`), biểu đồ cột so sánh & `6` bộ Confusion Matrix PNG | **PASS** | `18/18` lượt `observed` (`COMPLETE`) |
| Kiểm tra chất lượng (`pytest`, `ruff py310`, `pyrefly`, AST py310, UTF-8/LF, `SHA256SUMS`) | **PASS** | Sạch trên nhánh `feature/P2-W06-A3-model-comparison-charts` |
| Tích hợp PR / Nhánh trên GitHub (`[P2-W6-A3] Model Comparison & Charts`) | **HOLD_FOR_REVIEW** | Nhánh giữ cục bộ chờ nhóm trưởng duyệt (và lưu ý `W06-A2` cũng chưa mở PR lên `main`) |
