# BÁO CÁO KỸ THUẬT: BẢNG METRICS V1 VÀ TỔNG HỢP 3 HẠT GIỐNG (`CFG-0` THẬT) — SGOD-P2-W05-A3

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Tên đề tài chính thức** | Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán *(SGOD FL-BC-IDS)* |
| **Đơn vị & Nhóm thực hiện** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6 |
| **Mã nhiệm vụ & Giai đoạn** | `SGOD-P2-W05-A3` (`REQ-04`) · Giai đoạn 2 – Tuần 5 (`14/12/2026 – 20/12/2026`) |
| **Hợp đồng kiểm định** | `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True, zero_division=0.0)` · `7/7` lượt thật `observed` (`0` suy diễn `inferred`) |
| **Tác giả** | **Trúc Ngân** *(Vị trí A3 – Đánh giá thực nghiệm, tổng hợp Metrics v1 và đối chứng Ablation)* |

---

## 1. Bảng Metrics v1 (`results/w05_a3/metrics_v1.csv`, `15.002` mẫu Kiểm thử HCRL thật)

Toàn bộ `7/7` lượt chạy dưới đây đều mang nhãn **`observed`** trên tập Kiểm thử chung `15.002` mẫu (`require_comparable = True`):
- **Xác minh checkpoint (`checkpoint_frozen = True` + `SHA-256`):** Đạt **`3/7` lượt có tệp `.pt`/`.meta.json` bàn giao** (`18f seed 42`, `23f best seed 42`, `22f best seed 44` → `VERIFIED_FROZEN_SHA256`). Bốn lượt seed không phải best của Tuần 5 (`23f s43/s44`, `22f s42/s43`) đánh giá trực tiếp từ tệp `.npz` của `A2` và ghi trung thực trạng thái `PREDICTIONS_ONLY_NO_CKPT_EXPORTED` (`checkpoint_verified = False`, `checkpoint_frozen = None`).
- **Đối chiếu định danh mẫu (`sample_ids`):** Cả **`6/6` lượt W05** được kiểm chứng khớp tuyệt đối `15.002` ID duy nhất theo cùng thứ tự (`y_true_and_sample_ids_verified`); lượt `W04 18f` (di sản Tuần 4 không có trường `sample_ids`) được đối chiếu chặt qua vector nhãn `y_true` (`y_true_only_legacy_w04`).

| Mã lượt chạy (`run_id`) | Hồ sơ (`profile`) | Seed | `Accuracy` | `Precision (Macro)` | `Recall (Macro)` | `F1-Macro` | `F1-Weighted` | `Benign FPR` | `Attack AUC` | `Attack AP` | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A2_W04_18F_S42_REAL_100K` | `hcrl_frame_18` | `42` | `0.994067` | `0.957604` | `0.990355` | `0.972996` | `0.994198` | `0.006560` | `0.999601` | `0.998145` | `EVALUATED_OBSERVED` |
| `A2_W05_23F_S42_REAL_100K` | `b2_baseline_a_23` | `42` | `0.989468` | `0.922019` | `0.997441` | `0.954642` | `0.989936` | `0.012797` | `0.999399` | `0.996797` | `EVALUATED_OBSERVED` |
| `A2_W05_23F_S43_REAL_100K` | `b2_baseline_a_23` | `43` | `0.986335` | `0.901548` | `0.996679` | `0.939884` | `0.987279` | `0.016603` | `0.998976` | `0.994073` | `EVALUATED_OBSERVED` |
| `A2_W05_23F_S44_REAL_100K` | `b2_baseline_a_23` | `44` | `0.986135` | `0.901804` | `0.996631` | `0.940687` | `0.987001` | `0.016846` | `0.999344` | `0.996388` | `EVALUATED_OBSERVED` |
| `A2_W05_22F_S42_REAL_100K` | `b2_baseline_b_22` | `42` | `0.987602` | `0.912069` | `0.989999` | `0.941725` | `0.988561` | `0.013445` | `0.999179` | `0.995868` | `EVALUATED_OBSERVED` |
| `A2_W05_22F_S43_REAL_100K` | `b2_baseline_b_22` | `43` | `0.986668` | `0.913191` | `0.983411` | `0.939454` | `0.987551` | `0.013121` | `0.998949` | `0.994434` | `EVALUATED_OBSERVED` |
| `A2_W05_22F_S44_REAL_100K` | `b2_baseline_b_22` | `44` | `0.988735` | `0.941397` | `0.974582` | `0.953827` | `0.988913` | `0.008018` | `0.999117` | `0.995843` | `EVALUATED_OBSERVED` |

- **Kiểm định `zero_division`:** `has_zero_division = False` trên cả `7/7` lượt chạy (đủ cả `5` lớp `normal`, `dos`, `fuzzy`, `gear`, `rpm`).
- **Tách biệt `observed` so với `inferred`:** `100%` giá trị trong bảng đều là **`observed`**; không có bất kỳ giá trị nội suy (`inferred`) hay mô phỏng nào.

---

## 2. Bảng Tổng hợp 3 Hạt giống (`results/w05_a3/three_seed_summary.csv`, `ddof = 1`)

| Chỉ số | Hồ sơ | `Seed 42` | `Seed 43` | `Seed 44` | `Mean` | `Std (ddof=1)` | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---|
| `accuracy` | `b2_baseline_a_23` | `0.989468` | `0.986335` | `0.986135` | `0.987313` | `0.001869` | **`COMPLETE (3/3 seeds)`** |
| `f1_macro` | `b2_baseline_a_23` | `0.954642` | `0.939884` | `0.940687` | `0.945071` | `0.008299` | **`COMPLETE (3/3 seeds)`** |
| `f1_weighted` | `b2_baseline_a_23` | `0.989936` | `0.987279` | `0.987001` | `0.988072` | `0.001620` | **`COMPLETE (3/3 seeds)`** |
| `benign_fpr` | `b2_baseline_a_23` | `0.012797` | `0.016603` | `0.016846` | `0.015415` | `0.002271` | **`COMPLETE (3/3 seeds)`** |
| `accuracy` | `b2_baseline_b_22` | `0.987602` | `0.986668` | `0.988735` | `0.987668` | `0.001035` | **`COMPLETE (3/3 seeds)`** |
| `f1_macro` | `b2_baseline_b_22` | `0.941725` | `0.939454` | `0.953827` | `0.945002` | `0.007726` | **`COMPLETE (3/3 seeds)`** |
| `f1_weighted` | `b2_baseline_b_22` | `0.988561` | `0.987551` | `0.988913` | `0.988342` | `0.000707` | **`COMPLETE (3/3 seeds)`** |
| `benign_fpr` | `b2_baseline_b_22` | `0.013445` | `0.013121` | `0.008018` | `0.011528` | `0.003044` | **`COMPLETE (3/3 seeds)`** |
| `f1_macro` | `hcrl_frame_18` *(W04 ref)* | `0.972996` | `N/A` | `N/A` | `0.972996` | `N/A` | `PARTIAL (1/3 seeds)` |

### 2.1. Tỷ lệ bỏ sót tấn công theo từng lớp (`FNR` — `mean ± std`, `ddof = 1`)

| Hồ sơ | `FNR DoS` | `FNR Fuzzy` | `FNR Gear` | `FNR RPM` | Nhận xét kỹ thuật |
|---|---:|---:|---:|---:|---|
| `hcrl_frame_18` *(W04 s42)* | `0.000000` | `0.041667` | `0.000000` | `0.000000` | Bỏ sót `4,17%` trên lớp `fuzzy` |
| **`b2_baseline_a_23` (`23f`, 3 seeds)** | **`0.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** | **`0.000000 ± 0.000000`** | `0%` bỏ sót trên cả `4` lớp tấn công ở cả `3/3` seed |
| **`b2_baseline_b_22` (`22f`, 3 seeds)** | **`0.068207 ± 0.041952`** | `0.006944 ± 0.003007` | `0.000000 ± 0.000000` | `0.000000 ± 0.000000` | Bỏ cột `can_id_int` làm `FNR DoS` tăng lên **`6,82% ± 4,20%`** |

---

## 3. Trực quan hóa Ma trận Nhầm lẫn (`results/w05_a3/figures/`)

Đã xuất đủ `6` ảnh PNG (`counts` & `row-normalized`, trục **Hàng = Actual, Cột = Predicted**) cùng CSV/JSON tại `results/w05_a3/confusion_matrix/`:
- `a2_w04_18f_s42_real_100k_cm_{counts,normalized}.png`
- `a2_w05_23f_s42_real_100k_cm_{counts,normalized}.png` *(best `23f`)*
- `a2_w05_22f_s44_real_100k_cm_{counts,normalized}.png` *(best `22f`)*

Xem phân tích chi tiết đối chứng `23f` so với `22f` tại `reports/a3/week05/ABLATION_23F_VS_22F.md`.
