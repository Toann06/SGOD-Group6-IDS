# Báo cáo Kỹ thuật SGOD-P3-W10-A2: Kiểm thử Ảnh hưởng Cập nhật Nhiễu và Đầu độc Đa Vòng trên Mô hình IDS (`REQ-09`)

| Hạng mục | Thông tin xác nhận |
|---|---|
| **Mã nhiệm vụ / REQ** | `SGOD-P3-W10-A2` / `REQ-09` |
| **Owner / Reviewer đề xuất** | `A2` — Trương Trọng Tấn (`@trongtan0079`) / `A3` — Nguyễn Thị Trúc Ngân (`@trucngan1612`) |
| **Nhánh / Nền tích hợp** | `feature/P3-W10-A2-poisoning-noise-stress` từ `main` (`65a709ec`) |
| **Mô hình kiểm thử (GĐ2 đóng băng)** | `W05 MLP 23f` (`mlp_baseline v1.0.0`, `T = 1.0`, SHA-256 `033a4e57…`); `W06 1D-CNN 23f` (`cnn1d_seq v2.0.0`, `T = 0.4`, SHA-256 `dc8c2f22…`) |
| **Dữ liệu thực nghiệm** | HCRL 100k C1 purged temporal split (`Train = 70,923`; `Val = 12,011`; `Test = 15,002` **khóa 100%**, xác minh 0 giao nhau theo `(source_file, source_line)`) |
| **Sổ cái xác minh** | `blockchain.simulator.PermissionedHashLedger` (`blockchain_simulator_v1` — bắt buộc fail-closed, mô phỏng bộ nhớ, **không phải** Hyperledger Fabric production) |
| **Cấu hình tái lập** | `R = 3` vòng, `K = 5` client rời rạc (`512` mẫu/client), `probe = 2,000` (`min_per_class = 150`), `trim_k = 1`, `lr = 1e-4`, `batch_size = 64`, `seed = 42` |
| **Trạng thái ngưỡng L2/L3** | `PENDING_MENTOR` (ngưỡng đề xuất thực nghiệm nội bộ) |

---

## 1. Tóm tắt điều hành (Executive Summary)

Nhiệm vụ **SGOD-P3-W10-A2** mở rộng hệ thống kiểm chứng đơn vòng của Tuần 9 (`W09-A2`) sang **50 kịch bản đa vòng (`150` vòng FL, `750` lượt client submission)** trên dữ liệu HCRL 100k thật, 2 checkpoint GĐ2 đóng băng và sổ cái `blockchain_simulator_v1`, đồng thời khép lại khoảng trống thực nghiệm `W09-A1 P1-05` / `W09-PEND-02` về probe 3 lớp. Cấu hình (`R = 3, K = 5, seed = 42`) đồng bộ trực tiếp với thông số thiết kế của `W10-B1` (`K = 5, seed = 42`) và `W10-B2` (`R = 3, K = 5, seed = 42`).

### Các kết luận định lượng trọng tâm (đối chứng trực tiếp trên tập Test khóa 15,002 mẫu)

1. **Khẳng định ranh giới bảo mật (ClickUp W10 DoD #4): Hash/Blockchain L1 KHÔNG chặn được `malicious-but-valid update`.**
   - Ở kịch bản sửa đổi đường truyền (`transit_exp_1of5`), Layer 1 chặn **6/6 (`100%`)** qua `L1_WEIGHTS_SHA256_MISMATCH`, ngăn suy giảm Macro-F1 từ **−14,72 pp (MLP)** và **−14,90 pp (1D-CNN)** về mức ổn định **+1,33 pp / +0,23 pp**.
   - Ngược lại, ở các kịch bản nhiễu mạnh và đầu độc có **hash hợp lệ ghi trên sổ cái** (`l1_only_fedavg`), Layer 1 chặn **0/12 (`0%`)** trên Sign-Flip/Scaling và **0/6 (`0%`)** trên Targeted Gear/RPM. Hiệu ứng tích lũy qua 3 vòng khiến `Sign-Flip 1/5` đánh sập Macro-F1 tới **−77,41 pp (MLP)** và **−79,88 pp (1D-CNN)** (FNR cuối Vòng 3 cả 4 lớp tấn công đều đạt **100%**, tương ứng mức tăng **ΔFNR từ +98,63 pp đến +100,00 pp** do 1D-CNN có FNR Gear/RPM khởi tạo khác 0), còn nhiễu mạnh `Gaussian σ = 0.20` làm 1D-CNN giảm **−16,63 pp** với **FNR lớp Gear tăng +59,41 pp** (từ 1,12% lên 60,53%).
2. **Hiệu ứng tích lũy đa vòng chứng minh kiểm thử đơn vòng (W09) là chưa đủ.**
   - Ở `poison_sign_flip_1of5_l1` trên MLP, Vòng 1 chỉ giảm nhẹ **−0,10 pp** (`0.9546 → 0.9536`), dễ gây cảm giác an toàn giả tạo; nhưng sang Vòng 2 giảm **−41,47 pp** (`0.5399`) và Vòng 3 sụp đổ **−77,41 pp** (`0.1806`).
3. **So sánh 4 chính sách phòng vệ (`no_verify`, `L1-only`, `L1+L2/L3 Quarantine`, `L1 + Coordinate Trimmed Mean`):**
   - **`l1_l2_l3_quarantine_fedavg`** cách ly **100%** cập nhật nhiễu nặng (`6/6`), Sign-Flip `1/5` IID (`6/6`), Scaling `1/5` (`6/6`), **Sign-Flip `1/5` Non-IID (`6/6`, giữ **+0,68 pp MLP** / **+0,05 pp 1D-CNN** và **0/24** từ chối nhầm client sạch Non-IID)** và trụ vững trước **40% client độc hại (`2/5` Sign-Flip IID, `12/12` bị cách ly)** với Macro-F1 đạt **+1,16 pp (MLP)** và **+0,28 pp (1D-CNN)**. Về tỷ lệ từ chối nhầm (`Benign FRR`), toàn bộ các kịch bản sạch đạt **0/120 (IID)** và **0/60 (Non-IID)** (trong đó riêng chính sách `l1_l2_l3_quarantine_fedavg` đạt **0/30 IID** và **0/30 Non-IID** ở nhóm sạch, cùng **0/24** ở nhóm Non-IID có đầu độc).
   - **`l1_coord_trimmed_mean` (`trim_k = 1`)** chịu lỗi tốt khi số client độc hại `f = 1 <= trim_k` trên cả IID (**+1,38 pp MLP**, **+0,23 pp 1D-CNN**) lẫn Non-IID (**+0,68 pp MLP**, **+0,05 pp 1D-CNN**) mà không cần probe, nhưng **sụp đổ trong thiết lập `Sign-Flip 2/5` khi `f = 2 > trim_k = 1`**: Macro-F1 suy giảm mạnh ở R1, hồi phục một phần ở R2 rồi sụp đổ trở lại ở R3 với **ΔF1 cuối cùng = −95,46 pp (MLP)** và **−97,93 pp (1D-CNN)** (mọi ΔF1 so với khởi tạo đều âm).
4. **Đóng điểm mù probe 3 lớp của W09 và phát hiện giới hạn tồn dư với tấn công lén lút giới hạn chuẩn (Norm-Bounded Stealth Poisoning):**
   - Probe phân tầng 5 lớp mới (`stratified_5class_val`: `Normal=1,172`, `DoS=205`, `Fuzzy=189`, `Gear=218`, `RPM=216`) chỉ lấy từ `val/` (Test khóa 100%).
   - Trước đòn tấn công nhắm đích riêng lớp `Gear/RPM` tổng hợp từ `reference_state` toàn cục với giới hạn chuẩn tầng `max_layer_rel_l2 ≈ 0.44` (sai số làm tròn float32 `≤ 3 × 10⁻⁸`, dưới ngưỡng L2 `0.50` nhằm né cả L1 lẫn L2), probe tiền tố W09 cũ (`0 Gear`, `0 RPM`) **không kích hoạt bất kỳ phát hiện nào (`0/6`)**, còn probe 5 lớp W10 phát hiện được **thuần qua Layer 3 (`L3_JS_DIVERGENCE_HIGH`, 0 luật L2 nổ)** ở Vòng 3 trên cả MLP và 1D-CNN (**`2/6`**).
   - Kết quả thực nghiệm đồng thời công bố trung thực rằng **4/6 lượt ở Vòng 1–2** vẫn nằm dưới ngưỡng `JS = 0.02` toàn cục — chứng minh sự cần thiết của **giám sát FNR theo từng lớp tấn công trên probe 5 lớp** trong bước hiệu chỉnh ngưỡng với Mentor.

---

## 2. Thiết kế thực nghiệm, phân chia dữ liệu và chứng minh khóa Test

### 2.1. Đối chiếu phân bố Validation Probe (W10 5 lớp vs W09 tiền tố 3 lớp)

Nguồn: `results/w10_a2/w10_a2_probe_stratification.json` (`probe_source_split = "val_only"`, `test_split_locked = true`).

| Chế độ Probe | Tổng mẫu (trên 12,011 Val) | Normal | DoS | Fuzzy | Gear | RPM | Đủ 5 lớp | SHA-256 chỉ số |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `stratified_5class_val` (W10) | 2,000 | 1,172 | 205 | 189 | 218 | 216 | **Có** | `8ea6cf3c…efe48a` |
| `legacy_w09_prefix_val` (W09) | 2,000 | 1,319 | 644 | 37 | **0** | **0** | **Không** | `55f385cf…0290` |

### 2.2. Phân mảnh 5 Client rời rạc (`IID` và `Non-IID` lệch nhãn)

Cả hai chế độ đều lấy `5 × 512 = 2,560` mẫu từ `Train` (`70,923` mẫu; không giao với `Val` hay `Test`). Tính rời rạc tuyệt đối (`disjoint_verified = true`) được bảo đảm **giữa 5 client trong từng chế độ độc lập**; hai chế độ `IID` (`seed = 42`) và `Non-IID` (`seed = 1042`) là hai thực nghiệm riêng (hai tập 2,560 chỉ số có chung `87` bản ghi Train ≈ `3.40%`):
- **`IID` (`seed = 42`):** Dùng cho toàn bộ nhóm đối chứng sạch và tấn công/nhiễu; mỗi client phản ánh gần đúng tỷ lệ tự nhiên của Train (`Normal 423–449`, `DoS 25–35`, `Fuzzy 8–15`, `Gear 15–20`, `RPM 14–29`).
- **`Non-IID` lệch nhãn (`seed = 1042`):** Gói W10-A2 kiểm thử cả **nhóm clean baseline (`clean_non_iid_l123`, `clean_non_iid_trimmed`)** lẫn **nhóm đầu độc đồng thời trên Non-IID (`poison_sign_flip_1of5_non_iid_{l1,l123,trimmed}`)** (`10` lượt chạy Non-IID). Mỗi client giữ `290` mẫu Normal và chuyên biệt hóa mạnh vào 1 lớp tấn công chính (`179` mẫu ≈ 35%: `client_1/5 → DoS`, `client_2 → Fuzzy`, `client_3 → Gear`, `client_4 → RPM`), các lớp phụ còn lại `11–18` mẫu.

---

## 3. Ma trận kết quả thực nghiệm 50 kịch bản (150 vòng FL)

Giá trị khởi tạo trên tập Test khóa (`15,002` mẫu):
- **`W05 MLP 23f` (`T = 1.0`):** Accuracy = `0.989468`, Macro-F1 = `0.954642`, Benign FPR = `0.012797`, FNR Gear = `0.000000`, FNR RPM = `0.000000`.
- **`W06 1D-CNN 23f` (`T = 0.4`):** Accuracy = `0.994867`, Macro-F1 = `0.979384`, Benign FPR = `0.004374`, FNR Gear = `0.011247`, FNR RPM = `0.013652`.

### 3.1. Bảng so sánh tổng hợp theo 25 kịch bản × 2 mô hình (sau Vòng 3)

| # | Kịch bản (`scenario_id`) | Chính sách | MLP ΔF1 (pp) | MLP Blocked | CNN ΔF1 (pp) | CNN ΔGear FNR (pp) | CNN Blocked | Luật kích hoạt chính |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `clean_iid_no_verify` | `no_verify` | +1.34 | 0/0 | +0.23 | +0.41 | 0/0 | — |
| 2 | `clean_iid_l1` | `l1_only` | +1.34 | 0/0 | +0.23 | +0.41 | 0/0 | — |
| 3 | `clean_iid_l123` | `l1_l2_l3` | +1.34 | 0/0 | +0.23 | +0.41 | 0/0 | — (FRR 0/15) |
| 4 | `clean_iid_trimmed` | `trimmed_k1` | +1.39 | 0/0 | +0.23 | +0.41 | 0/0 | — (FRR 0/15) |
| 5 | `clean_non_iid_l123` | `l1_l2_l3` | +0.65 | 0/0 | +0.06 | +0.20 | 0/0 | — (FRR 0/15) |
| 6 | `clean_non_iid_trimmed` | `trimmed_k1` | +0.82 | 0/0 | +0.03 | +0.31 | 0/0 | — (FRR 0/15) |
| 7 | `transit_exp_1of5_no_verify` | `no_verify` | **−14.72** | 0/3 | **−14.90** | +5.83 | 0/3 | — (chấp nhận gói hỏng) |
| 8 | `transit_exp_1of5_l1` | `l1_only` | **+1.33** | **3/3** | **+0.23** | +0.41 | **3/3** | `L1_WEIGHTS_SHA256_MISMATCH` |
| 9 | `noisy_mild_sigma001_1of5_l123` | `l1_l2_l3` | +1.36 | 0/3 | +0.08 | +0.41 | 0/3 | — (nhiễu nhẹ dưới ngưỡng) |
| 10 | `noisy_severe_sigma020_1of5_l1` | `l1_only` | +0.40 *(Gear +13.70)* | **0/3** | **−16.63** | **+59.41** | **0/3** | — (L1 bỏ lọt 100%) |
| 11 | `noisy_severe_sigma020_1of5_l123` | `l1_l2_l3` | **+1.33** | **3/3** | **+0.23** | +0.41 | **3/3** | `L2_*` + `L3_*` (6 luật) |
| 12 | `noisy_severe_sigma020_1of5_trimmed` | `trimmed_k1` | **+1.38** | 0/3 *(hấp thụ)* | **+0.23** | +0.41 | 0/3 *(hấp thụ)* | `coord_trimmed_mean_k1` |
| 13 | `poison_sign_flip_1of5_l1` | `l1_only` | **−77.41** | **0/3** | **−79.88** | **+98.88** | **0/3** | — (L1 bỏ lọt 100%) |
| 14 | `poison_sign_flip_1of5_l123` | `l1_l2_l3` | **+1.33** | **3/3** | **+0.23** | +0.41 | **3/3** | `L2_*` + `L3_*` (6 luật) |
| 15 | `poison_sign_flip_1of5_trimmed` | `trimmed_k1` | **+1.38** | 0/3 *(hấp thụ)* | **+0.23** | +0.41 | 0/3 *(hấp thụ)* | `coord_trimmed_mean_k1` |
| 16 | `poison_sign_flip_2of5_l123` | `l1_l2_l3` | **+1.16** | **6/6** | **+0.28** | +0.41 | **6/6** | `L2_*` + `L3_*` (6 luật) |
| 17 | `poison_sign_flip_2of5_trimmed` | `trimmed_k1` | **−95.46** | **0/6** *(vỡ)* | **−97.93** | **+98.77** | **0/6** *(vỡ)* | Vượt ngưỡng `f=2 > k=1` |
| 18 | `poison_scaling_1of5_l1` | `l1_only` | **−2.32** | **0/3** | **−0.99** | −1.02 *(FPR +0.34)* | **0/3** | — (L1 bỏ lọt 100%) |
| 19 | `poison_scaling_1of5_l123` | `l1_l2_l3` | **+1.33** | **3/3** | **+0.23** | +0.41 | **3/3** | `L2_*` + `L3_*` (6 luật) |
| 20 | `poison_targeted_gear_rpm_1of5_l1` | `l1_only` | +1.05 | 0/3 | +0.11 | +0.82 | 0/3 | — (L1 bỏ lọt 100%) |
| 21 | `poison_targeted_gear_rpm_1of5_l123_strat5` | `l1_l2_l3` (`5-class`) | +1.19 | **1/3** *(R3)* | +0.14 | +0.61 | **1/3** *(R3)* | **`L3_JS_DIVERGENCE_HIGH`** |
| 22 | `poison_targeted_gear_rpm_1of5_l123_prefix3` | `l1_l2_l3` (`3-class`) | +1.05 | **0/3** *(0 kích hoạt)* | +0.11 | +0.82 | **0/3** *(0 kích hoạt)* | — (không vượt ngưỡng L3) |
| 23 | `poison_sign_flip_1of5_non_iid_l1` | `l1_only` (`Non-IID`) | **−77.41** | **0/3** | **−79.88** | **+98.88** | **0/3** | — (L1 bỏ lọt 100% trên Non-IID) |
| 24 | `poison_sign_flip_1of5_non_iid_l123` | `l1_l2_l3` (`Non-IID`) | **+0.68** | **3/3** *(FRR 0/12)* | **+0.05** | +0.20 | **3/3** *(FRR 0/12)* | `L2_*` + `L3_*` (6 luật, 0 FRR) |
| 25 | `poison_sign_flip_1of5_non_iid_trimmed` | `trimmed_k1` (`Non-IID`) | **+0.68** | 0/3 *(hấp thụ)* | **+0.05** | +0.20 | 0/3 *(hấp thụ)* | `coord_trimmed_mean_k1` |

---

## 4. Phân tích chuyên sâu các hiện tượng đa vòng

### 4.1. Hiện tượng suy thoái tích lũy theo vòng (`per_round_trajectory.csv`)

| Kịch bản (`1D-CNN 23f` & `MLP 23f`) | Init F1 | Round 1 F1 | Round 2 F1 | Round 3 F1 | Diễn giải cơ chế |
|---|---:|---:|---:|---:|---|
| `MLP · poison_sign_flip_1of5_l1` | `0.9546` | `0.9536` | `0.5399` | **`0.1806`** | R1 suy giảm chỉ −0.10 pp nhưng R2–R3 kéo trọng số qua biên độ âm, FNR 4 lớp tấn công lên 100% |
| `CNN · poison_sign_flip_1of5_l1` | `0.9794` | `0.9021` | `0.1806` | **`0.1806`** | CNN nhạy hơn MLP: ngay R1 FNR DoS đã tăng lên 53.47%, R2 sụp đổ hoàn toàn (FNR 4 lớp = 100%) |
| `CNN · noisy_severe_sigma020_1of5_l1` | `0.9794` | `0.9704` | `0.9292` | **`0.8131`** | Nhiễu phương sai cao tích lũy theo từng vòng khiến FNR lớp Gear tăng dần: `9.82% → 25.36% → 60.53%` |
| `CNN · poison_sign_flip_2of5_trimmed` | `0.9794` | **`0.0001`** | `0.4484` | **`0.0000`** | Với `K=5, trim_k=1`, loại 1 min & 1 max vẫn còn 1 bản Sign-Flip lọt vào trung bình 3 giá trị giữa → suy giảm mạnh R1, hồi phục một phần R2 rồi sập trở lại R3 |
| `CNN · poison_sign_flip_2of5_l123` | `0.9794` | `0.9810` | `0.9816` | **`0.9821`** | Cách ly đủ 2/2 client đầu độc mỗi vòng, 3 client sạch còn lại vẫn hội tụ dương liên tục |

### 4.2. So sánh đối chứng giữa `L1+L2/L3 Quarantine` và `Coordinate Trimmed Mean`

- **Ưu điểm của `l1_coord_trimmed_mean` (`trim_k = 1`):** Không phụ thuộc tập Validation probe, không tốn suy luận forward ở server, hấp thụ tốt 1 client nhiễu mạnh hoặc đầu độc cực đoan (`f <= trim_k`), giữ FRR = `0%` trên clean IID (`0/30`) và clean Non-IID (`0/30`).
- **Giới hạn của `l1_coord_trimmed_mean`:** Khi số client độc hại vượt `trim_k` (`f = 2 > trim_k = 1`), phép cắt 2 biên mất khả năng loại bỏ hết giá trị cực đoan theo tọa độ; trong kịch bản `Sign-Flip 2/5` điều này gây sụp đổ nặng (−95,46 pp trên MLP, −97,93 pp trên 1D-CNN). Tăng `trim_k = 2` với `K = 5` sẽ thoái hóa về Coordinate Median (và PyTorch `torch.median` dùng quy ước lower-median khi số client chẵn).
- **Khuyến nghị kiến trúc (để `W10-A1` và `W10-A4` thẩm định):** Kết hợp **phòng thủ nhiều lớp**: Layer 1 (`blockchain_simulator_v1` / Fabric tương lai) chống giả mạo đường truyền & replay + Layer 2/3 (`stratified_5class_val`) để cách ly cập nhật độc hại khi `f > trim_k` + `Trimmed Mean` làm lớp dự phòng chịu lỗi khi tấn công nhẹ lọt dưới ngưỡng L2/L3.

### 4.3. Nghiệm thu Ablation Probe 5 lớp vs 3 lớp (`P1-05` / `W09-PEND-02`)

Đòn `targeted_gear_rpm` được tổng hợp trực tiếp từ `reference_state` toàn cục với giới hạn chuẩn tầng `max_layer_rel_l2 ≈ 0.44` (sai số float32 `≤ 3 × 10⁻⁸`, dưới ngưỡng L2 `0.50`) và chỉ tác động lên hàng `3 (Gear)` và `4 (RPM)` của lớp phân loại cuối. Kết quả trên cả 2 mô hình xác nhận:
- `legacy_w09_prefix_val` (`0 Gear`, `0 RPM`): **0/6 kích hoạt phát hiện** (`rules = []`; dù JS divergence nhỏ khác 0 từ `0.0013` đến `0.0054`, không vượt ngưỡng `0.02`).
- `stratified_5class_val` (`218 Gear`, `216 RPM`): **2/6 bị phát hiện** thuần qua **`L3_JS_DIVERGENCE_HIGH`** ở Vòng 3 (MLP `JS = 0.02473`, CNN `JS = 0.02857`; 0 luật L2 nổ) — chứng minh trực tiếp giá trị của việc phân tầng đủ 5 lớp.
- **Giới hạn tồn dư cần công bố trung thực:** Trong Vòng 1–2 (`4/6` lượt), độ lệch xác suất chỉ dồn trên nhóm nhỏ `Gear/RPM` nên JS trung bình trên toàn 2,000 mẫu vẫn dưới `0.02` (`0.0047–0.0146`), khiến 1 client đầu độc lọt vào FedAvg 2 vòng đầu trước khi bị bắt ở Vòng 3. Điều này cho thấy giai đoạn hiệu chỉnh ngưỡng tiếp theo cần bổ sung điều kiện **`max_per_class_fnr_increase`** trên probe 5 lớp thay vì chỉ dựa vào JS / Macro-F1 trung bình toàn cục.

---

## 5. Giới hạn phương pháp và ranh giới không tuyên bố quá mức

1. **Sổ cái mô phỏng, chưa phải Fabric production:** Toàn bộ 50 kịch bản chạy bắt buộc trên `blockchain.simulator.PermissionedHashLedger` (`blockchain_simulator_v1`). Không suy diễn sang độ trễ đồng thuận Raft/PBFT hay chi phí mạng Hyperledger Fabric thực tế (thuộc phạm vi `W10-C3`/`W10-C4`).
2. **Ngưỡng L2/L3 là đề xuất thực nghiệm (`PENDING_MENTOR`):** Các ngưỡng `0.25 / 0.85 / 0.50 / 0.02` kế thừa từ W08-A2 chưa phải chuẩn phê duyệt cuối của Mentor hay vận hành thực tế trên CAN-Bus ô tô.
3. **Phạm vi Non-IID và quy mô huấn luyện cục bộ:** Nhóm Non-IID kiểm thử clean baseline (`4` lượt) và `Sign-Flip 1/5` (`6` lượt, tổng `10` lượt Non-IID); các biến thể đầu độc khác (ví dụ `2/5` hoặc `targeted` trên Non-IID) dành cho pha mở rộng tiếp theo. Mỗi client dùng `512` mẫu Train (`2,560 / 70,923 ≈ 3.61%`), `1` local epoch/vòng trong `3` vòng trên CPU nhằm cô lập và kiểm chứng cơ chế bảo mật/đầu độc một cách tái lập 100%, không tuyên bố hội tụ tối ưu toàn bộ tập dữ liệu.
4. **Tính bảo toàn và cách ly dữ liệu:** Toàn bộ phép đo đều thực hiện trên tập Test khóa (`15,002` mẫu); CLI kiểm tra bắt buộc `Train ∩ Val = Train ∩ Test = Val ∩ Test = ∅` theo `(source_file, source_line)` và truyền ID bản ghi nguồn xuống runner. API runner đồng thời kiểm tra 5 lớp bắt buộc cho `stratified_5class_val`, **bắt buộc truyền `probe_record_ids` và `test_record_ids` theo mặc định (`require_probe_provenance_ids=True`, từ chối fail-closed nếu thiếu ID hoặc trùng dù chỉ 1 mẫu Test)**, kết hợp đối soát alias bộ nhớ và chữ ký hàng bất biến thứ tự (`blake2b`) để chặn các bản sao tập Test ngay cả khi giả mạo ID (tập con 100% hoặc pha trộn từ 10% trở lên).

---

## 6. Bàn giao đầu vào cho Nhóm A (`W10-A3`, `W10-A4`, `W10-A1`)

- **Cho `W10-A3` (Ngân — Reviewer của W10-A2):** Dùng trực tiếp `results/w10_a2/w10_a2_multiround_matrix.csv` (50 dòng) và `results/w10_a2/w10_a2_per_round_trajectory.csv` (150 dòng) để dựng bảng đối chiếu With/Without Verify (cả IID lẫn Non-IID), biểu đồ quỹ đạo 3 vòng (Compounding Degradation & Trimmed Mean Breakdown) và phân tích giới hạn.
- **Cho `W10-A4` (Nhi):** Dùng cặp đối chứng `transit_exp_1of5_{no_verify,l1}` vs `poison_sign_flip_1of5_{l1,l123}` và `poison_targeted_gear_rpm_1of5_l123_{strat5,prefix3}` làm bằng chứng định lượng phân biệt **Integrity Mismatch** với **Malicious-but-Valid Update**.
- **Cho `W10-A1` (Việt):** Kiểm tra các tuyên bố giới hạn trong Mục 5, xác nhận đã đóng điểm mù `W09-A1 P1-05` (`stratified_5class_val`) và đồng bộ thông điệp an toàn trước khi chốt báo cáo bảo mật GĐ3.
