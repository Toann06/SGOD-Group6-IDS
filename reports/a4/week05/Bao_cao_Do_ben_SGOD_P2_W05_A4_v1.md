# BÁO CÁO ĐỘ BỀN VỮNG V1, ĐỘ NHẠY CAN ID & DANH MỤC LỖ HỔNG CHO TUẦN 6 (`SGOD-P2-W05-A4`)

| Thuộc tính | Thông tin chi tiết |
|---|---|
| **Đề tài** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ** | `SGOD-P2-W05-A4` (Giai đoạn 2 — Tuần 5: `14/12/2026 – 20/12/2026`, hạn chót `20/12`) |
| **Sinh viên phụ trách** | **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`) |
| **Đầu vào phụ thuộc** | `P2-W5-A2` (best checkpoints `23f` & `22f`, 6 tệp dự đoán 3 seeds `[42, 43, 44]`), `P2-W4-A4` (PR #31) |
| **Người nhận bàn giao** | **A2 (Trương Trọng Tấn)** — căn cứ nâng cấp `1D-CNN/LSTM` Tuần 6; **Mentor** |
| **Nhánh Git** | `feature/P2-W05-A4-robustness-and-error-audit` |

---

## 1. Tóm tắt Điều hành

Nhiệm vụ **`SGOD-P2-W05-A4`** thực hiện kiểm định toàn diện độ bền vững (*robustness*), độ nhạy khi bỏ/thay đổi `CAN ID` (`23f` so với `22f`), hiệu chuẩn xác suất và phân tích các dạng dự đoán sai trên cả hai checkpoint tốt nhất của `P2-W5-A2`:
- `checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt` (`23` đặc trưng, có `can_id_int`, xác minh khớp 100% `checkpoint_sha256` & `state_dict_sha256`).
- `checkpoints/w05_a2/mlp_b2_baseline_b_22_best.pt` (`22` đặc trưng, loại bỏ cột `can_id_int` trực tiếp, xác minh khớp 100% `checkpoint_sha256` & `state_dict_sha256`).

**4 phát hiện trọng tâm bàn giao cho A2 Tuần 6:**
1. **Loại bỏ cột `can_id_int` trực tiếp (`22f`) giảm mạnh báo động giả và lỗi tự tin cao:** So với `23f`, cấu hình `22f` giữ `Macro-F1` gần như tương đương (`0.945002` so với `0.945071`), giảm **`Benign FPR`** từ `1.54%` xuống `1.15%` (`-0.39%`) và giảm một nửa số lỗi tự tin cao (`conf ≥ 0.90`) từ **`98.67`** xuống **`48.67` mẫu/seed**.
2. **Phân biệt rõ bất biến cấu trúc và nhạy cảm đặc trưng thời gian theo `CAN ID`:**
   - Trên `23f`, thay đổi cột `can_id_int` trực tiếp làm lật `3.91%` (xáo trộn 11-bit), `6.45%` (`0x000`), `11.91%` (`0x7FF`) và `21.68%` (ngoài miền `4095`).
   - Trên `22f`, mô hình **bất biến cấu trúc `0.00%`** khi chỉ đổi cột `can_id_int` (vì không có cột này), **nhưng khi xáo trộn `CAN ID` và tính lại 5 đặc trưng thời gian phụ thuộc ID (`can_id_recomputed_temporal_shuffle`) thì tỷ lệ lật nhãn thực nghiệm đạt `16.21%`** — chứng minh `22f` vẫn phụ thuộc gián tiếp vào `CAN ID` qua các đặc trưng thời gian.
3. **Lớp hiếm `fuzzy` và đột biến thời gian `IAT`:** Trên tổng `576` mẫu thật `fuzzy` (3 seeds × 192 mẫu), cả `23f` và `22f` có **`0/576` lỗi tự tin cao (`conf ≥ 0.90`)** và `Fuzzy FNR` rất thấp (`0.00%` ở `23f`, `0.69%` ở `22f`). Điểm yếu chính nằm ở `Fuzzy Precision` (`~65.8%`, nhiều mẫu `normal` bị báo nhầm sang `fuzzy`) và đột biến `IAT 10x` làm lật tới **`20.70%` (`23f`) / `20.51%` (`22f`)** dự đoán — củng cố nhu cầu nâng cấp **`1D-CNN / LSTM`** ở Tuần 6.
4. **Cổng chặn đầu vào `src/w05_a4/guards.py::validate_raw_can_batch()` đạt 100% từ chối lỗi biên:** Chặn đầy đủ `NaN/Inf`, giá trị số thập phân không nguyên ở `CAN ID` / `DLC` / byte payload (`1.5`, `7.5`), `DLC > 8`, `CAN ID > 2047` và lệch `DLC/payload_mask`.

---

## 2. Phân tích Lỗi, Hiệu chuẩn & Lớp hiếm trên 3 Hạt giống Thật (`23f` vs `22f`)

Nguồn dữ liệu: 6 tệp dự đoán thật `results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz` (`15,002` mẫu Kiểm thử/tệp, gồm `192` mẫu `fuzzy`/tệp = `576` mẫu `fuzzy`/3 seeds, khớp 100% với `w05_a2_ablation_summary.csv`).

### 2.1. Tổng hợp 3 seeds (`mean ± std`, `ddof = 0` khớp `W5-A2`) & Chênh lệch `22f − 23f`

| Chỉ số (`15,002` mẫu Test × 3 seeds) | `b2_baseline_a_23` (`23f`) | `b2_baseline_b_22` (`22f`) | Delta (`22f − 23f`) |
|---|---:|---:|---:|
| **Accuracy** | `0.987313 ± 0.001526` | `0.987668 ± 0.000845` | `+0.000355` |
| **Macro-F1** | `0.945071 ± 0.006776` | `0.945002 ± 0.006309` | `-0.000069` |
| **Weighted-F1** | `0.988072 ± 0.001323` | `0.988342 ± 0.000577` | `+0.000270` |
| **Benign FPR (càng thấp càng tốt)** | `0.015415 ± 0.001854` | `0.011528 ± 0.002485` | **`-0.003887`** |
| **ECE-10 (Calibration Error)** | `0.004491 ± 0.000687` | `0.006945 ± 0.001297` | `+0.002454` |
| **Brier Score** | `0.020640 ± 0.003011` | `0.018865 ± 0.001620` | `-0.001775` |
| **Tổng lỗi tự tin cao (`conf ≥ 0.90`)** | `98.67 ± 23.47` mẫu | **`48.67 ± 7.04` mẫu** | **`-50.00` mẫu** |
| **Fuzzy Precision (`192` mẫu/seed)** | `0.657663 ± 0.040232` | `0.658709 ± 0.063917` | `+0.001046` |
| **Fuzzy Recall (`192` mẫu/seed)** | `1.000000 ± 0.000000` | `0.993056 ± 0.002455` | `-0.006944` |
| **Fuzzy FNR (`192` mẫu/seed)** | `0.000000 ± 0.000000` | `0.006944 ± 0.002455` | `+0.006944` |
| **Lỗi tự tin cao trên mẫu thật `fuzzy` (`conf ≥ 0.90`)** | **`0 / 576` (`0.00%`)** | **`0 / 576` (`0.00%`)** | `0` |

### 2.2. Chi tiết từng seed (`results/w05_a4/ablation_23f_vs_22f_error_audit.csv`)

| Profile | Seed | Accuracy | Macro-F1 | Benign FPR | ECE-10 | Tổng lỗi | Lỗi tự tin cao (`≥0.90`) | Fuzzy Precision | Fuzzy Recall | Fuzzy FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `23f` | `42` | `0.989468` | `0.954642` | `0.012797` | `0.003991` | `158` | `76` | `0.713755` | `1.000000` | `0.000000` |
| `23f` | `43` | `0.986335` | `0.939884` | `0.016603` | `0.005462` | `205` | `131` | `0.621359` | `1.000000` | `0.000000` |
| `23f` | `44` | `0.986135` | `0.940687` | `0.016846` | `0.004019` | `208` | `89` | `0.637874` | `1.000000` | `0.000000` |
| `22f` | `42` | `0.987602` | `0.941725` | `0.013445` | `0.007486` | `186` | `58` | `0.610224` | `0.994792` | `0.005208` |
| `22f` | `43` | `0.986668` | `0.939454` | `0.013121` | `0.008199` | `200` | `41` | `0.616883` | `0.989583` | `0.010417` |
| `22f` | `44` | `0.988735` | `0.953827` | `0.008018` | `0.005149` | `169` | `47` | `0.749020` | `0.994792` | `0.005208` |

---

## 3. Kết quả Kiểm thử Độ bền vững & Độ nhạy `CAN ID` (32 Kịch bản)

Thực thi trực tiếp trên 2 checkpoint thật `mlp_b2_baseline_a_23_best.pt` và `mlp_b2_baseline_b_22_best.pt` qua bộ mẫu thăm dò xác định (`512` mẫu neo theo `train_only_standard_scaler`, byte payload lượng tử hóa nguyên `[0..255]`, `100%` đầu ra hữu hạn).

| Nhóm kiểm thử | Kịch bản nhiễu / biên | Guard chặn? | Flip Rate `23f` | L1 Shift `23f` | Flip Rate `22f` | L1 Shift `22f` |
|---|---|---|---:|---:|---:|---:|
| **Nhiễu Payload** | `payload_gaussian_sigma_0.01` | Không | `0.00%` | `0.0082` | `0.39%` | `0.0130` |
| **Nhiễu Payload** | `payload_gaussian_sigma_0.05` | Không | `1.56%` | `0.0301` | `1.37%` | `0.0459` |
| **Nhiễu Payload** | `payload_gaussian_sigma_0.10` | Không | `2.93%` | `0.0685` | `4.10%` | `0.0976` |
| **Nhiễu Payload** | `payload_gaussian_sigma_0.25` | Không | `8.20%` | `0.1792` | `9.96%` | `0.2026` |
| **Biên Payload** | `payload_boundary_all_0x00` | Không | `2.54%` | `0.0629` | `16.99%` | `0.3488` |
| **Biên Payload** | `payload_boundary_all_0xFF` | Không | **`70.90%`** | `1.5207` | **`52.73%`** | `1.0628` |
| **Biên DLC** | `dlc_boundary_0` / `dlc_boundary_1` | Không | `1.37%` | `0.0460` | `5.66%` | `0.1233` |
| **Biên DLC (OOD)** | `dlc_ood_value_9` | **Có (100%)** | `0.59%` | `0.0259` | `2.15%` | `0.0592` |
| **Biên Mask (OOD)** | `dlc_mask_mismatch` | **Có (100%)** | `1.37%` | `0.0564` | **`16.99%`** | `0.4942` |
| **Biên Thời gian** | `iat_flood_all_zero` | Không | `0.98%` | `0.0216` | `3.32%` | `0.0719` |
| **Biên Thời gian** | `iat_burst_spike_10x` | Không | **`20.70%`** | `0.4343` | **`20.51%`** | `0.4186` |
| **Độ nhạy CAN ID (23f)** | `can_id_set_zero_0x000` | Không | `6.45%` | `0.1603` | — *(xem bên dưới)* | — |
| **Độ nhạy CAN ID (23f)** | `can_id_set_max_0x7FF` | Không | `11.91%` | `0.2398` | — | — |
| **Độ nhạy CAN ID (23f)** | `can_id_random_11bit_shuffle` | Không | `3.91%` | `0.0899` | — | — |
| **Độ nhạy CAN ID (23f)** | `can_id_ood_4095` | **Có (100%)** | **`21.68%`** | `0.4413` | — | — |
| **Bất biến cấu trúc (22f)** | `can_id_removed_invariance_check` *(không có cột ID)* | Không | — | — | **`0.00%`** | `0.0000` |
| **Nhạy cảm thực nghiệm (22f)** | `can_id_recomputed_temporal_shuffle` *(tính lại 5 đặc trưng thời gian theo ID)* | Không | — | — | **`16.21%`** | `0.3024` |

---

## 4. Danh mục Lỗ hổng & Khuyến nghị cho Tuần 6 (`results/w05_a4/weakness_catalog_w06.json`)

| Mã | Mức độ | Điểm yếu / Lỗ hổng phát hiện | Khuyến nghị cụ thể cho A2 (Nâng cấp `1D-CNN/LSTM` Tuần 6) |
|---|---|---|---|
| **W05-A4-W01** | **HIGH** | `Benign FPR` cao (`1.54%` ở `23f`, `1.15%` ở `22f`), tập trung báo động giả `normal → fuzzy` (`fuzzy Precision ~65.8%`). | Nâng cấp sang **`1D-CNN / LSTM`** trên cửa sổ chuỗi 3D (`sequence_3d`) để tận dụng ngữ cảnh liên khung, lọc bỏ nhiễu đơn khung. |
| **W05-A4-W02** | **HIGH** | Lỗi tự tin cao (`conf ≥ 0.90`) lớn (`98.67` mẫu ở `23f`, `48.67` mẫu ở `22f`) do `weighted CrossEntropyLoss` đẩy logit cực đoan. | Thử nghiệm **label smoothing (`ε = 0.05`)** hoặc **temperature scaling** trên tập `validation` trước khi đóng băng checkpoint Tuần 6. |
| **W05-A4-W03** | **HIGH** | `23f` nhạy với thay đổi `CAN ID` trực tiếp (`3.91%–21.68%`), còn `22f` vẫn lật `16.21%` khi tính lại đặc trưng thời gian theo ID. | Giữ bắt buộc cặp đối chứng **`23f` vs `22f`** cho `1D-CNN/LSTM`; bổ sung **CAN-ID dropout** hoặc kịch bản tấn công ID lạ ở Tuần 6. |
| **W05-A4-W04** | **MEDIUM** | Đột biến `IAT 10x` làm lật `~20.6%` dự đoán; bão hòa payload `0xFF` làm lật `52.7%–70.9%`. | Áp dụng **`log1p` / robust clipping** cho đặc trưng `IAT` trước khi tạo cửa sổ chuỗi và bổ sung augmentation nhiễu nhẹ payload/IAT. |
| **W05-A4-W05** | **MEDIUM** | Hàm `model.forward()` thuần chưa tự chặn `DLC > 8`, giá trị thập phân không nguyên, `DLC/payload_mask` lệch hoặc `can_id_int > 2047`. | Gắn bắt buộc **`src.w05_a4.guards.validate_raw_can_batch()`** ở cổng đầu vào suy luận & `Flower Client` trước bước `StandardScaler`. |
| **W05-A4-W06** | **LOW** | Còn sai khác dự đoán giữa 3 hạt giống `[42, 43, 44]` trên các khung biên `normal/fuzzy`. | Duy trì giao thức đánh giá 3 hạt giống `[42, 43, 44]` và công bố đầy đủ `mean ± std` cho toàn bộ thí nghiệm Tuần 6. |

---

## 5. Bằng chứng Kiểm thử & Toàn vẹn Artifact

- **Cấu trúc chuẩn DoD:** Đầy đủ `src/w05_a4/`, `scripts/w05_a4/`, `tests/w05_a4/`, `results/w05_a4/`, `docs/w05_a4/` và báo cáo `reports/a4/week05/Bao_cao_Do_ben_SGOD_P2_W05_A4_v1.md`.
- **Kiểm thử tự động (`tests/w05_a4/test_w05_a4_robustness.py`):** **5/5 PASSED** (xác minh checkpoint SHA-256, input guard chặn cả giá trị thập phân không nguyên `1.5/7.5`, đối khớp 3-seed với A2, xác minh `CAN ID` sensitivity cho cả `23f` và `22f`, kiểm tra `LF` & `SHA256SUMS.txt`).
- **Kiểm tra tĩnh & Vệ sinh:** `ruff check --target-version py310` `0` lỗi, AST Python 3.10 hợp lệ, `pyrefly` `0` lỗi, `0` CRLF, `0` BOM, `0` đường dẫn máy cá nhân, `0` xung đột với `main` và PR `#40/#41/#42`.
