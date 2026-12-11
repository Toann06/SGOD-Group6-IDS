# SGOD-P2-W5-A3 — BÁO CÁO METRICS V1 & KHUNG ĐÁNH GIÁ 3-SEED

| Thuộc tính | Giá trị xác minh thực tế |
|---|---|
| **Task ID / Requirement** | `P2-W5-A3` / `REQ-04` |
| **Owner / Reviewer** | **Owner:** `A3` · **Reviewer:** `A2` |
| **Nhánh Git** | `feature/P2-W05-A3-metrics-v1-and-ablation` |
| **Evaluator Contract** | `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` (`SGOD_P2_W05_EVAL_V1`) |
| **Nguồn cấu hình khóa** | `configs/w04_a3/experiment_config.json` (`v1.0-locked`, SHA-256 `553d43b8621d539ea472104d58b04b0ff58de9aa5f4d85b0c4a28af44dd9b7df`) |
| **Trạng thái tổng thể** | **`PARTIAL_WAITING_FOR_A2_CHECKPOINTS`** *(Đã hoàn tất 100% code, unit test `15/15 PASS`, đánh giá `1/1` `.npz` thật từ A2 W04; đang chờ `6/6` `.npz` của `23f`/`22f` × 3 seeds từ A2)* |

---

## 1. Thiết kế Metrics v1 (`w05_a3/src/metrics.py` & `confusion_matrix.py`)

1. **Chế độ nhãn hỗ trợ:**
   - **Binary (`hcrl_binary_2`):** `["normal", "attack"]` (`0..1`).
   - **Multiclass (`hcrl_multiclass_5` mặc định):** `["normal", "dos", "fuzzy", "gear", "rpm"]` (`0..4`), hoặc bảng nhãn tùy biến có kiểm định (`class_order` không trùng, `num_classes >= 2`).
2. **Chỉ số triển khai & chính sách `zero_division`:**
   - Tính Accuracy, Precision, Recall, F1-score **từng lớp**, **Macro average**, **Micro average**, **Weighted average**, `Benign FPR`, `Attack ROC-AUC` và `Attack Average Precision` (`P(Attack) = 1 - P(Benign)`).
   - Chính sách `zero_division` cấu hình tại `w05_a3/config/metrics_config.json` (`0.0` mặc định, hỗ trợ `1.0`, `"warn"`, `"raise"`). Mọi trường hợp mẫu số `tp+fp == 0` hoặc `tp+fn == 0` đều được ghi nhận tường minh qua `missing_in_true`, `missing_in_pred`, `zero_precision_classes`, `zero_recall_classes` và `has_zero_division` — **không bao giờ xuất `NaN` hoặc che giấu lỗi chia cho 0**.
3. **Confusion Matrix:**
   - Trục chuẩn cố định: **Hàng = `Actual` (`y_true`), Cột = `Predicted` (`y_pred`)**.
   - Giữ đủ `C×C` lớp theo `class_order` kể cả khi có lớp vắng mặt trong tập dự đoán.
   - Xuất đồng thời `.csv`, `.json` và ảnh trực quan `.png` (raw counts + row-normalized) tại `w05_a3/results/confusion_matrix/` và `w05_a3/results/figures/`.

---

## 2. Bảng Metrics v1 (`w05_a3/results/metrics_v1.csv`)

> **Phân biệt nguồn giá trị:** Dòng `A2_W04_18F_S42_REAL_100K` mang nhãn **`observed`** (đo trực tiếp từ `results/w04_a2/real_hcrl_100k_test_predictions.npz` + `checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.{pt,meta.json}`). 6 slot `23f`/`22f` của Tuần 5 chưa có tệp bàn giao từ A2 nên giữ nguyên **`MISSING_A2_ARTIFACT` (`not_available`)** — không nội suy hoặc giả lập.

| Model/Profile | Seed | Dataset/Split | Origin / Type | Accuracy | Precision (Macro) | Recall (Macro) | F1-Macro | F1-Weighted | Benign FPR | Samples | Classes | Evaluation Status |
|---|---:|---|---|---|---|---|---|---|---|---:|---:|---|
| `mlp_baseline` / `hcrl_frame_18` | `42` | `HCRL_c1_c2_export_100k / test` | `REAL` / `observed` | `0.994067` | `0.957604` | `0.990355` | `0.972996` | `0.994198` | `0.006560` | `15,002` | `5` | `EVALUATED_OBSERVED` |
| `mlp_baseline` / `b2_baseline_a_23` | `42` | `pending / test` | `PENDING_A2_DELIVERY` / `not_available` | — | — | — | — | — | — | `0` | `5` | `MISSING_A2_ARTIFACT` |
| `mlp_baseline` / `b2_baseline_a_23` | `43` | `pending / test` | `PENDING_A2_DELIVERY` / `not_available` | — | — | — | — | — | — | `0` | `5` | `MISSING_A2_ARTIFACT` |
| `mlp_baseline` / `b2_baseline_a_23` | `44` | `pending / test` | `PENDING_A2_DELIVERY` / `not_available` | — | — | — | — | — | — | `0` | `5` | `MISSING_A2_ARTIFACT` |
| `mlp_baseline` / `b2_baseline_b_22` | `42` | `pending / test` | `PENDING_A2_DELIVERY` / `not_available` | — | — | — | — | — | — | `0` | `5` | `MISSING_A2_ARTIFACT` |
| `mlp_baseline` / `b2_baseline_b_22` | `43` | `pending / test` | `PENDING_A2_DELIVERY` / `not_available` | — | — | — | — | — | — | `0` | `5` | `MISSING_A2_ARTIFACT` |
| `mlp_baseline` / `b2_baseline_b_22` | `44` | `pending / test` | `PENDING_A2_DELIVERY` / `not_available` | — | — | — | — | — | — | `0` | `5` | `MISSING_A2_ARTIFACT` |

- **Các chỉ số bổ sung quan sát được trên `A2_W04_18F_S42_REAL_100K`:** `Attack ROC-AUC = 0.999601`, `Attack AP = 0.998145`, `Micro-F1 = 0.994067`, `Weighted Precision = 0.994520`, `Weighted Recall = 0.994067`, `zero_division = False`.
- **Ranh giới kiểm định Checkpoint (`checkpoint_verification_mode = sha256_and_metadata_only`):** `Phase2Evaluator` kiểm tra trực tiếp `checkpoint_frozen=True`, `checkpoint_sha256` trên tệp `.pt`, `model_signature`, `feature_order`, `n_features`, `class_order` và đọc các mảng dự đoán đã lưu sẵn trong `.npz` (`allow_pickle=False`). Do môi trường hiện tại chưa cài PyTorch (`torch_available = False`), evaluator **không chạy forward inference trực tiếp từ trọng số `.pt`**.

### 2.1. Chi tiết từng lớp & Confusion Matrix (`A2_W04_18F_S42_REAL_100K`, `15,002` mẫu)

| Class (`class_id`) | Support (True) | Predicted Count | TP | FP | FN | Precision | Recall | F1-Score | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `normal (0)` | `12,347` | `12,273` | `12,266` | `7` | `81` | `0.999430` | `0.993440` | `0.996426` | `0.006560` |
| `dos (1)` | `606` | `606` | `606` | `0` | `0` | `1.000000` | `1.000000` | `1.000000` | `0.000000` |
| `fuzzy (2)` | `192` | `221` | `184` | `37` | `8` | `0.832579` | `0.958333` | `0.891041` | `0.041667` |
| `gear (3)` | `978` | `1,023` | `978` | `45` | `0` | `0.956012` | `1.000000` | `0.977511` | `0.000000` |
| `rpm (4)` | `879` | `879` | `879` | `0` | `0` | `1.000000` | `1.000000` | `1.000000` | `0.000000` |

Ma trận nhầm lẫn (`Actual \ Predicted`):

| Actual \ Predicted | `normal` | `dos` | `fuzzy` | `gear` | `rpm` |
|---|---:|---:|---:|---:|---:|
| `normal` | **12,266** | 0 | 37 | 44 | 0 |
| `dos` | 0 | **606** | 0 | 0 | 0 |
| `fuzzy` | 7 | 0 | **184** | 1 | 0 |
| `gear` | 0 | 0 | 0 | **978** | 0 |
| `rpm` | 0 | 0 | 0 | 0 | **879** |

- Hình ảnh minh họa: [a2_w04_18f_s42_real_100k_cm_counts.png](../results/figures/a2_w04_18f_s42_real_100k_cm_counts.png) và [a2_w04_18f_s42_real_100k_cm_normalized.png](../results/figures/a2_w04_18f_s42_real_100k_cm_normalized.png).

---

## 3. Bảng Tổng hợp 3-Seed (`observed` vs `inferred`)

> Quy định: `seeds = [42, 43, 44]`, `ddof = 1`. Khi số seed hợp lệ `n < 2`, `Std` để trống (`N/A` — chưa xác định) và `Status` ghi `PARTIAL (1/3 seeds)`. Tuyệt đối không gộp kết quả khác dataset/split/protocol hoặc trộn `observed` với `inferred`.

| Metric | Profile | Seed 1 (`42`) | Seed 2 (`43`) | Seed 3 (`44`) | Mean | Std | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `accuracy` | `hcrl_frame_18` | `0.994067` *(observed)* | `N/A` | `N/A` | `0.994067` | `N/A` | `PARTIAL (1/3 seeds)` |
| `precision` | `hcrl_frame_18` | `0.957604` *(observed)* | `N/A` | `N/A` | `0.957604` | `N/A` | `PARTIAL (1/3 seeds)` |
| `recall` | `hcrl_frame_18` | `0.990355` *(observed)* | `N/A` | `N/A` | `0.990355` | `N/A` | `PARTIAL (1/3 seeds)` |
| `f1_macro` | `hcrl_frame_18` | `0.972996` *(observed)* | `N/A` | `N/A` | `0.972996` | `N/A` | `PARTIAL (1/3 seeds)` |
| `f1_weighted` | `hcrl_frame_18` | `0.994198` *(observed)* | `N/A` | `N/A` | `0.994198` | `N/A` | `PARTIAL (1/3 seeds)` |
| `benign_fpr` | `hcrl_frame_18` | `0.006560` *(observed)* | `N/A` | `N/A` | `0.006560` | `N/A` | `PARTIAL (1/3 seeds)` |
| `accuracy .. benign_fpr` | `b2_baseline_a_23` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `MISSING (0/3 seeds)` |
| `accuracy .. benign_fpr` | `b2_baseline_b_22` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `MISSING (0/3 seeds)` |

- **Ghi chú `observed` vs `inferred`:** Không có giá trị nào trong các bảng trên là `inferred`. Toàn bộ số liệu `18f seed 42` được đo trực tiếp từ tệp dự đoán A2 trên lát cắt `100k` dòng HCRL thật (`15,002` mẫu test); các ô `N/A` chỉ kích hoạt khi A2 bàn giao đủ `6` tệp `.npz` (`23f/22f × [42,43,44]`, dự kiến `17/12/2026`).
