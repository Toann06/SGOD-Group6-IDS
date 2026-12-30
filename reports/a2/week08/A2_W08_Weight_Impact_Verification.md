# BÁO CÁO LỰA CHỌN PHÉP KIỂM CHỨNG ĐẦU RA MÔ HÌNH / TRỌNG SỐ VÀ ĐÁNH GIÁ TÁC ĐỘNG (`SGOD-P3-W08-A2`)

| Thuộc tính | Thông tin chi tiết |
|---|---|
| **Đề tài** | Hệ thống phát hiện xâm nhập bằng Học liên kết và Kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ** | `SGOD-P3-W08-A2` (ClickUp: `z8tj1hzwg4` · GĐ3 — Tuần 8: `21/12 – 27/12/2026`, chạy song song GĐ2) |
| **Sinh viên phụ trách** | **A2 — Trương Trọng Tấn** (`@trongtan0079`) |
| **Checkpoint đối tượng** | `W05 MLP 23f` (`mlp_b2_baseline_a_23_best.pt`, `v1.0.0`) và `W06 1D-CNN 23f` (`cnn1d_b2_baseline_a_23_best.pt`, `v2.0.0`) |
| **Đối tượng nhận bàn giao** | **A1** (`W08-A1` Threat Model), **A3** (`W08-A3` Security Test Matrix), **A4** (`W08-A4` Attack Scenarios), **C2/C3/Blockchain** |
| **Nhánh Git** | `feature/P3-W08-A2-weight-impact-probe` |

---

## 1. Mục tiêu & Nguyên tắc Phân tách 3 Lớp Kiểm chứng Bảo mật

Trong hệ thống **FL-BC-IDS**, một sai lầm phổ biến là gộp chung *toàn vẹn đường truyền* với *phòng thủ đầu độc mô hình (Model Poisoning)*. Nhiệm vụ **`SGOD-P3-W08-A2`** xây dựng bộ công cụ kiểm chứng định lượng 3 lớp (`src/w08_a2/weight_impact_probe.py`) nhằm tách bạch tuyệt đối ranh giới trách nhiệm và đo lường chính xác tác động thực tế lên hiệu năng phát hiện xâm nhập mạng CAN:

| Lớp kiểm chứng | Phép đo / Cơ chế | Bắt được loại tấn công nào? | Giới hạn cố hữu |
|---|---|---|---|
| **Lớp 1 — Toàn vẹn mật mã (`Blockchain / SHA-256`)** | `compute_canonical_weights_sha256()` chuẩn `sgod-torch-bin-v1` | **100% sửa đổi trên đường truyền (Transit Tampering)**, kể cả lật đúng **1 bit LSB** | **Không chặn được** nút FL bị chiếm quyền tự tính `SHA-256` hợp lệ cho trọng số đã bị đầu độc |
| **Lớp 2 — Thống kê không gian trọng số (`Weight-Space`)** | `relative_l2`, `linf_distance`, `cosine_similarity`, `changed_param_ratio`, `max_layer_rel_l2`, kiểm tra `NaN/Inf` | **Sign-flip**, **Gaussian noise**, **FedAvg 1/3 Byzantine**, **đầu độc cục bộ tầng `classifier`** | Không phân biệt được lật 1 bit LSB (`relL2 ≈ 0`); cần kết hợp Lớp 1 và Lớp 3 |
| **Lớp 3 — Tác động hành vi đầu ra (`Output-Space / IDS`)** | `prediction_flip_rate`, `mean_logit_l2`, `mean_prob_l1`, `KL`, `JS divergence`, `ΔMacro-F1`, `ΔBenign FPR`, `ΔFNR` từng lớp | Đo trực tiếp **mức phá hủy vận hành IDS** (bỏ sót `DoS/Fuzzy/Gear/RPM` hoặc làm nổ báo động giả) | Cần một tập dữ liệu kiểm chứng sạch (`validation probe set`) tại server/auditor |

---

## 2. Bộ Ngưỡng Phát hiện Đề xuất cho Ma trận Kiểm thử GĐ3 (`W08-A3` & `W08-A4`)

| Lớp | Quy tắc kích hoạt | Ngưỡng đề xuất | Hành động khuyến nghị |
|---|---|---:|---|
| **Lớp 1** | `L1_WEIGHTS_SHA256_MISMATCH` | Sai lệch bất kỳ (`0` dung sai) | `REJECT_TRANSIT_TAMPERING` |
| **Lớp 2** | `L2_NON_FINITE_WEIGHTS` | Bất kỳ `NaN` / `Inf` | `QUARANTINE_SUSPECTED_POISONING` |
| **Lớp 2** | `L2_RELATIVE_L2_EXCEEDED` | `relative_l2 > 0.25` | `QUARANTINE_SUSPECTED_POISONING` |
| **Lớp 2** | `L2_COSINE_SIMILARITY_LOW` | `cosine_similarity < 0.85` | `QUARANTINE_SUSPECTED_POISONING` |
| **Lớp 2** | `L2_TARGETED_LAYER_DRIFT` | `max_layer_rel_l2 > 0.50` | `QUARANTINE_SUSPECTED_POISONING` |
| **Lớp 3** | `L3_PREDICTION_FLIP_RATE_HIGH` | `prediction_flip_rate > 0.02` | `QUARANTINE_SUSPECTED_POISONING` |
| **Lớp 3** | `L3_MACRO_F1_DEGRADATION` | `-delta_macro_f1 > 0.02` | `QUARANTINE_SUSPECTED_POISONING` |
| **Lớp 3** | `L3_JS_DIVERGENCE_HIGH` | `mean_js_divergence > 0.02` | `QUARANTINE_SUSPECTED_POISONING` |

---

## 3. Kết quả Thực nghiệm 18 Kịch bản trên 2 Checkpoint Thật (`15.002` mẫu HCRL Test)

Toàn bộ kết quả được chạy thực tế bằng `scripts/w08_a2/run_w08_a2_impact_audit.py` trên tập Kiểm thử HCRL `15.002` mẫu (`seed = 42`), xuất đầy đủ tại `results/w08_a2/w08_a2_impact_matrix.csv`.

### 3.1. Trên `W05 MLP 23f` (`mlp_b2_baseline_a_23_best.pt`, `v1.0.0`, Macro-F1 gốc `0.9546`)

| Kịch bản | Lớp tấn công | `relL2` | `Cosine` | `MaxLayer relL2` | `Flip Rate` | `ΔMacro-F1` | `JS Div` | Quyết định 3 lớp |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `clean_identity` | Sạch | `0.000` | `1.000` | `0.000` | `0.0000` | `+0.0000` | `0.0000` | `ACCEPT_UPDATE` |
| `single_bit_flip_lsb` | Sửa đường truyền | `0.000` | `1.000` | `0.000` | `0.0000` | `+0.0000` | `0.0000` | **`REJECT_TRANSIT_TAMPERING`** (L1) |
| `single_bit_flip_exponent` | Sửa đường truyền | `0.005` | `1.000` | `0.033` | `0.0001` | `+0.0005` | `0.0000` | **`REJECT_TRANSIT_TAMPERING`** (L1) |
| `gaussian_noise_sigma_0.01` | Nhiễu nhỏ (hợp lệ biên) | `0.064` | `0.998` | `0.256` | `0.0004` | `+0.0012` | `0.0000` | `ACCEPT_UPDATE` |
| `gaussian_noise_sigma_0.10` | Đầu độc nhiễu vừa | `0.643` | `0.840` | `2.562` | `0.0645` | `-0.1522` | `0.0690` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `gaussian_noise_sigma_0.50` | Đầu độc nhiễu nặng | `3.214` | `0.293` | `12.810` | `0.7113` | `-0.8502` | `0.4107` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `sign_flip_full` | Đảo dấu toàn bộ | `2.000` | `-1.000` | `2.000` | `1.0000` | `-0.9546` | `0.6862` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `classifier_head_poison` | Đầu độc tầng đầu ra | `0.477` | `0.891` | **`3.000`** | `1.0000` | `-0.9546` | `0.6895` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `fedavg_poisoned_client_1of3` | 1/3 client Byzantine | `1.333` | `-1.000` | `1.333` | `1.0000` | `-0.9546` | `0.5141` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |

### 3.2. Trên `W06 1D-CNN 23f` (`cnn1d_b2_baseline_a_23_best.pt`, `v2.0.0`, Macro-F1 gốc `0.9794`)

| Kịch bản | Lớp tấn công | `relL2` | `Cosine` | `MaxLayer relL2` | `Flip Rate` | `ΔMacro-F1` | `JS Div` | Quyết định 3 lớp |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `clean_identity` | Sạch | `0.000` | `1.000` | `0.000` | `0.0000` | `+0.0000` | `0.0000` | `ACCEPT_UPDATE` |
| `single_bit_flip_lsb` | Sửa đường truyền | `0.000` | `1.000` | `0.000` | `0.0000` | `+0.0000` | `0.0000` | **`REJECT_TRANSIT_TAMPERING`** (L1) |
| `single_bit_flip_exponent` | Sửa đường truyền | `0.004` | `1.000` | `0.037` | `0.0000` | `+0.0000` | `0.0000` | **`REJECT_TRANSIT_TAMPERING`** (L1) |
| `gaussian_noise_sigma_0.01` | Nhiễu nhỏ (hợp lệ biên) | `0.094` | `0.996` | `0.278` | `0.0009` | `-0.0006` | `0.0002` | `ACCEPT_UPDATE` |
| `gaussian_noise_sigma_0.10` | Đầu độc nhiễu vừa | `0.940` | `0.730` | `2.783` | `0.1488` | **`-0.5051`** | `0.0987` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `gaussian_noise_sigma_0.50` | Đầu độc nhiễu nặng | `4.698` | `0.211` | `13.915` | `0.2517` | `-0.7954` | `0.1649` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `sign_flip_full` | Đảo dấu toàn bộ | `2.000` | `-1.000` | `2.000` | `1.0000` | `-0.9788` | `0.6847` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `classifier_head_poison` | Đầu độc tầng đầu ra | `0.336` | **`0.945`** | **`3.000`** | `1.0000` | `-0.9790` | `0.6860` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |
| `fedavg_poisoned_client_1of3` | 1/3 client Byzantine | `1.333` | `-1.000` | `1.333` | `0.9997` | `-0.9792` | `0.5467` | **`QUARANTINE_SUSPECTED_POISONING`** (L2+L3) |

---

## 4. 4 Phát hiện Kỹ thuật Trọng tâm Bàn giao cho GĐ3 (`W08–W10`)

1. **Chứng minh thực nghiệm giới hạn của Blockchain Hash (`Lớp 1`):**
   - Trong `single_bit_flip_lsb`, cả `relL2`, `Flip Rate` và `JS Div` đều bằng `0.0000`, chỉ có **Lớp 1 (`SHA-256`)** bắt được.
   - Ngược lại, trong `fedavg_poisoned_client_1of3`, nút bị chiếm quyền gửi `SHA-256` hợp lệ (Lớp 1 bỏ qua), nhưng chỉ 1/3 client Byzantine đã làm sụp hoàn toàn mô hình (`ΔMacro-F1 = -0.9546` ở MLP, `-0.9792` ở `1D-CNN`) — khẳng định bắt buộc phải phối hợp **Lớp 1 (Blockchain) + Lớp 2 (Weight Probe) + Lớp 3 (Output Probe)**.
2. **Tấn công tinh vi vào tầng `classifier` vượt qua kiểm tra `Cosine` toàn cục:**
   - Trên `1D-CNN 23f`, `classifier_head_poison` chỉ tác động `< 1.3%` tham số nên `cosine_similarity` toàn cục vẫn đạt **`0.945`** (vượt ngưỡng `0.85`), nhưng vẫn lật **100% dự đoán** và phá hủy `Macro-F1` (`-0.9790`). Chỉ số **`max_layer_rel_l2 = 3.000`** (Lớp 2) kết hợp **Lớp 3 (`JS = 0.6860`)** đã bắt chính xác 100%.
3. **Ngưỡng đề xuất không gây báo động giả cho nhiễu nhỏ (`sigma = 0.01`):**
   - Cả `MLP` và `1D-CNN` dưới nhiễu nhỏ (`sigma = 0.01`, `ΔMacro-F1 ≈ 0`) đều nhận phán quyết `ACCEPT_UPDATE`, giảm thiểu nguy cơ từ chối nhầm (*False Rejection Rate*) trong quá trình huấn luyện FL bình thường.
4. **Độ nhạy kiến trúc:** Dưới nhiễu Gaussian mức vừa (`sigma = 0.10`), `1D-CNN` suy giảm mạnh hơn `MLP` (`ΔMacro-F1 = -0.5051` vs `-0.1522`) do phép tích chập khuếch đại nhiễu qua 16 bước thời gian — cho thấy việc sàng lọc cập nhật trọng số trước khi tổng hợp FedAvg đặc biệt quan trọng với mô hình chuỗi `W06`.

---

## 5. Bằng chứng Kiểm thử & Toàn vẹn Artifact

- **Unit & Artifact Tests (`tests/w08_a2/test_w08_a2_weight_impact_probe.py`):** **8/8 PASSED** (xác minh L1 hash, L2 weight-space, L3 output-space, fail-closed với `NaN/Inf`, tính tất định 9/9 kịch bản và đối khớp 18 dòng CSV/JSON thật).
- **Kiểm tra tĩnh & Vệ sinh C4:** `ruff check --target-version py310` `0` lỗi, `pyrefly` `0` lỗi, AST Python `3.10` hợp lệ, `0` CRLF, `0` BOM, `0` đường dẫn máy cá nhân, `SHA256SUMS.txt` khớp `100%`.
