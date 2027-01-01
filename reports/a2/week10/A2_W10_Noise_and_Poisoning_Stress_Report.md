# Báo cáo Kỹ thuật SGOD-P3-W10-A2: Kiểm thử Ảnh hưởng Cập nhật Nhiễu và Đầu độc Đa Vòng trên Mô hình IDS (`REQ-09`)

| Hạng mục | Thông tin xác nhận |
|---|---|
| **Mã nhiệm vụ / REQ** | `SGOD-P3-W10-A2` / `REQ-09` |
| **Owner / Reviewer đề xuất** | `A2` — Trương Trọng Tấn (`@trongtan0079`) / `A3` — Nguyễn Thị Trúc Ngân (`@trucngan1612`) |
| **Nhánh / Nền tích hợp** | `feature/P3-W10-A2-poisoning-noise-stress` từ `main` (`65a709ec`) |
| **Mô hình kiểm thử (GĐ2 đóng băng)** | `W05 MLP 23f` (`mlp_baseline v1.0.0`, `T = 1.0`, SHA-256 `033a4e57…`); `W06 1D-CNN 23f` (`cnn1d_seq v2.0.0`, `T = 0.4`, SHA-256 `dc8c2f22…`) |
| **Dữ liệu thực nghiệm** | HCRL 100k C1 purged temporal split (`Train = 70,923`; `Val = 12,011`; `Test = 15,002` **khóa 100%**) |
| **Sổ cái xác minh** | `blockchain.simulator.PermissionedHashLedger` (`blockchain_simulator_v1` — mô phỏng bộ nhớ, **không phải** Hyperledger Fabric production) |
| **Cấu hình tái lập** | `R = 3` vòng, `K = 5` client rời rạc (`512` mẫu/client), `probe = 2,000` (`min_per_class = 150`), `trim_k = 1`, `lr = 1e-4`, `batch_size = 64`, `seed = 42` |
| **Trạng thái ngưỡng L2/L3** | `PENDING_MENTOR` (ngưỡng đề xuất thực nghiệm nội bộ) |

---

## 1. Tóm tắt điều hành (Executive Summary)

Nhiệm vụ **SGOD-P3-W10-A2** mở rộng hệ thống kiểm chứng đơn vòng của Tuần 9 (`W09-A2`) sang **44 kịch bản đa vòng (`132` vòng FL, `660` lượt client submission)** trên dữ liệu HCRL 100k thật, 2 checkpoint GĐ2 đóng băng và sổ cái `blockchain_simulator_v1`, đồng thời khép lại khoảng trống thực nghiệm `W09-A1 P1-05` / `W09-PEND-02` về probe 3 lớp.

### Các kết luận định lượng trọng tâm (đối chứng trực tiếp trên tập Test khóa 15,002 mẫu)

1. **Khẳng định ranh giới bảo mật (ClickUp W10 DoD #4): Hash/Blockchain L1 KHÔNG chặn được `malicious-but-valid update`.**
   - Ở kịch bản sửa đổi đường truyền (`transit_exp_1of5`), Layer 1 chặn **6/6 (`100%`)** qua `L1_WEIGHTS_SHA256_MISMATCH`, ngăn suy giảm Macro-F1 từ **−14,72 pp (MLP)** và **−14,90 pp (1D-CNN)** về mức ổn định **+1,33 pp / +0,23 pp**.
   - Ngược lại, ở các kịch bản nhiễu mạnh và đầu độc có **hash hợp lệ ghi trên sổ cái** (`l1_only_fedavg`), Layer 1 chặn **0/12 (`0%`)** trên Sign-Flip/Scaling và **0/6 (`0%`)** trên Targeted Gear/RPM. Hiệu ứng tích lũy qua 3 vòng khiến `Sign-Flip 1/5` đánh sập Macro-F1 tới **−77,41 pp (MLP)** và **−79,88 pp (1D-CNN)** (FNR các lớp tấn công lên **98,6%–100%**), còn nhiễu mạnh `Gaussian σ = 0.20` làm 1D-CNN giảm **−16,63 pp** với **FNR lớp Gear tăng +59,41 pp** (từ 1,12% lên 60,53%).
2. **Hiệu ứng tích lũy đa vòng chứng minh kiểm thử đơn vòng (W09) là chưa đủ.**
   - Ở `poison_sign_flip_1of5_l1` trên MLP, Vòng 1 chỉ giảm nhẹ **−0,10 pp** (`0.9546 → 0.9536`), dễ gây cảm giác an toàn giả tạo; nhưng sang Vòng 2 giảm **−41,47 pp** (`0.5399`) và Vòng 3 sụp đổ **−77,41 pp** (`0.1806`).
3. **So sánh 4 chính sách phòng vệ (`no_verify`, `L1-only`, `L1+L2/L3 Quarantine`, `L1 + Coordinate Trimmed Mean`):**
   - **`l1_l2_l3_quarantine_fedavg`** cách ly **100%** cập nhật nhiễu nặng (`6/6`), Sign-Flip `1/5` (`6/6`), Scaling `1/5` (`6/6`) và đặc biệt trụ vững trước **40% client độc hại (`2/5` Sign-Flip, `12/12` bị cách ly)** với Macro-F1 đạt **+1,16 pp (MLP)** và **+0,28 pp (1D-CNN)**, đồng thời giữ **0/120 (IID)** và **0/60 (Non-IID)** từ chối nhầm (`Benign FRR = 0.0%`).
   - **`l1_coord_trimmed_mean` (`trim_k = 1`)** chịu lỗi tốt khi số client độc hại `f = 1 <= trim_k` (giữ **+1,38 pp MLP** và **+0,23 pp 1D-CNN** trước cả `σ = 0.20` lẫn `Sign-Flip 1/5` mà không cần probe), nhưng **sụp đổ hoàn toàn tại điểm gãy Byzantine `f = 2/5 > trim_k = 1`**: Macro-F1 rơi xuống **−95,46 pp (MLP)** và **−97,93 pp (1D-CNN)** (dao động âm-dương ở Vòng 1–2–3).
4. **Đóng điểm mù probe 3 lớp của W09 và phát hiện giới hạn tồn dư với tấn công lén lút giới hạn chuẩn (Norm-Bounded Stealth Poisoning):**
   - Probe phân tầng 5 lớp mới (`stratified_5class_val`: `Normal=1,172`, `DoS=205`, `Fuzzy=189`, `Gear=218`, `RPM=216`) chỉ lấy từ `val/` (Test khóa 100%).
   - Trước đòn tấn công nhắm đích riêng lớp `Gear/RPM` có giới hạn chuẩn tầng `max_layer_rel_l2 <= 0.44 < 0.50` (cố tình né cả L1 lẫn L2), probe tiền tố W09 cũ (`0 Gear`, `0 RPM`) **mù hoàn toàn (`0/6`, 0% bị chặn)**, còn probe 5 lớp W10 phát hiện được **thuần qua Layer 3 (`L3_JS_DIVERGENCE_HIGH`, không cần luật L2)** ở Vòng 3 trên cả MLP và 1D-CNN (**`2/6`**).
   - Tuy nhiên, kết quả thực nghiệm cũng công bố trung thực rằng **4/6 lượt ở Vòng 1–2** vẫn lọt dưới ngưỡng `JS = 0.02` toàn cục — chứng minh sự cần thiết của **giám sát FNR theo từng lớp tấn công trên probe 5 lớp** trong bước hiệu chỉnh ngưỡng với Mentor.

---

## 2. Thiết kế thực nghiệm, phân chia dữ liệu và chứng minh khóa Test

### 2.1. Đối chiếu phân bố Validation Probe (W10 5 lớp vs W09 tiền tố 3 lớp)

Nguồn: `results/w10_a2/w10_a2_probe_stratification.json` (`probe_source_split = "val_only"`, `test_split_locked = true`).

| Chế độ Probe | Tổng mẫu (trên 12,011 Val) | Normal | DoS | Fuzzy | Gear | RPM | Đủ 5 lớp | SHA-256 chỉ số |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `stratified_5class_val` (W10) | 2,000 | 1,172 | 205 | 189 | 218 | 216 | **Có** | `8ea6cf3c…efe48a` |
| `legacy_w09_prefix_val` (W09) | 2,000 | 1,319 | 644 | 37 | **0** | **0** | **Không** | `55f385cf…0290` |

### 2.2. Phân mảnh 5 Client rời rạc (`IID` và `Non-IID` lệch nhãn)

Cả hai chế độ đều lấy **strictly disjoint** `5 × 512 = 2,560` mẫu từ `Train` (`70,923` mẫu; `disjoint_verified = true`, không giao với `Val` hay `Test`):
- **`IID` (`seed = 42`):** Mỗi client phản ánh gần đúng tỷ lệ tự nhiên của Train (`Normal 423–449`, `DoS 25–35`, `Fuzzy 8–15`, `Gear 15–20`, `RPM 14–29`).
- **`Non-IID` lệch nhãn (`seed = 1042`):** Mỗi client giữ `290` mẫu Normal và chuyên biệt hóa mạnh vào 1 lớp tấn công chính (`179` mẫu, tương ứng ~35% dữ liệu cục bộ: `client_1/5 → DoS`, `client_2 → Fuzzy`, `client_3 → Gear`, `client_4 → RPM`), các lớp tấn công còn lại chỉ `11–18` mẫu.

---

## 3. Ma trận kết quả thực nghiệm 44 kịch bản (132 vòng FL)

Giá trị khởi tạo trên tập Test khóa (`15,002` mẫu):
- **`W05 MLP 23f` (`T = 1.0`):** Accuracy = `0.989468`, Macro-F1 = `0.954642`, Benign FPR = `0.012797`, FNR Gear = `0.000000`, FNR RPM = `0.000000`.
- **`W06 1D-CNN 23f` (`T = 0.4`):** Accuracy = `0.994867`, Macro-F1 = `0.979384`, Benign FPR = `0.004374`, FNR Gear = `0.011247`, FNR RPM = `0.013652`.

### 3.1. Bảng so sánh tổng hợp theo 22 kịch bản × 2 mô hình (sau Vòng 3)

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
| 22 | `poison_targeted_gear_rpm_1of5_l123_prefix3` | `l1_l2_l3` (`3-class`) | +1.05 | **0/3** *(mù)* | +0.11 | +0.82 | **0/3** *(mù)* | — (mù Gear/RPM 100%) |

---

## 4. Phân tích chuyên sâu các hiện tượng đa vòng

### 4.1. Hiện tượng suy thoái tích lũy theo vòng (`per_round_trajectory.csv`)

| Kịch bản (`1D-CNN 23f` & `MLP 23f`) | Init F1 | Round 1 F1 | Round 2 F1 | Round 3 F1 | Diễn giải cơ chế |
|---|---:|---:|---:|---:|---|
| `MLP · poison_sign_flip_1of5_l1` | `0.9546` | `0.9536` | `0.5399` | **`0.1806`** | R1 suy giảm chỉ −0.10 pp nhưng R2–R3 kéo trọng số qua biên độ âm, sụp đổ hoàn toàn 4 lớp tấn công |
| `CNN · poison_sign_flip_1of5_l1` | `0.9794` | `0.9021` | `0.1806` | **`0.1806`** | CNN nhạy hơn MLP: ngay R1 FNR DoS đã tăng lên 53.47%, R2 sụp đổ hoàn toàn |
| `CNN · noisy_severe_sigma020_1of5_l1` | `0.9794` | `0.9704` | `0.9292` | **`0.8131`** | Nhiễu phương sai cao tích lũy theo từng vòng khiến FNR lớp Gear tăng dần: `9.82% → 25.36% → 60.53%` |
| `CNN · poison_sign_flip_2of5_trimmed` | `0.9794` | **`0.0001`** | `0.4484` | **`0.0000`** | Với `K=5, trim_k=1`, loại 1 min & 1 max vẫn còn 1 bản đầu độc lọt vào trung bình 3 giá trị giữa → dao động sập toàn cục |
| `CNN · poison_sign_flip_2of5_l123` | `0.9794` | `0.9810` | `0.9816` | **`0.9821`** | Cách ly đủ 2/2 client đầu độc mỗi vòng, 3 client sạch còn lại vẫn hội tụ dương liên tục |

### 4.2. So sánh đối chứng giữa `L1+L2/L3 Quarantine` và `Coordinate Trimmed Mean`

- **Ưu điểm của `l1_coord_trimmed_mean` (`trim_k = 1`):** Không phụ thuộc tập Validation probe, không tốn suy luận forward ở server, hấp thụ tốt 1 client nhiễu mạnh hoặc đầu độc cực đoan (`f <= trim_k`), giữ FRR = `0%` trên cả IID và Non-IID.
- **Điểm yếu chí tử của `l1_coord_trimmed_mean`:** Giới hạn toán học cứng `f <= trim_k < K/2`. Khi `f = 2/5` vượt `trim_k = 1`, mô hình sụp đổ tức thì (−95,46 pp đến −97,93 pp). Muốn tăng `trim_k = 2` đòi hỏi `K >= 5` sẽ thoái hóa về Coordinate Median (làm tăng phương sai trên Non-IID).
- **Khuyến nghị kiến trúc (để `W10-A1` và `W10-A4` thẩm định):** Kết hợp **phòng thủ nhiều lớp**: Layer 1 (`blockchain_simulator_v1` / Fabric tương lai) chống giả mạo đường truyền & replay + Layer 2/3 (`stratified_5class_val`) để cách ly cập nhật độc hại vượt `f > trim_k` + `Trimmed Mean` làm lớp dự phòng chịu lỗi khi tấn công nhẹ lọt dưới ngưỡng L2/L3.

### 4.3. Nghiệm thu Ablation Probe 5 lớp vs 3 lớp (`P1-05` / `W09-PEND-02`)

Đòn `targeted_gear_rpm` được thiết kế với ràng buộc biên chuẩn `max_layer_rel_l2 <= 0.44 < 0.50` và chỉ tác động lên hàng `3 (Gear)` và `4 (RPM)` của lớp phân loại cuối. Kết quả trên cả 2 mô hình xác nhận:
- `legacy_w09_prefix_val` (`0 Gear`, `0 RPM`): **0/6 bị phát hiện** (`rules = []`).
- `stratified_5class_val` (`218 Gear`, `216 RPM`): **2/6 bị phát hiện** thuần qua **`L3_JS_DIVERGENCE_HIGH`** ở Vòng 3 (0 luật L2 nổ) — chứng minh trực tiếp giá trị của việc phân tầng đủ 5 lớp.
- **Giới hạn tồn dư cần công bố trung thực:** Trong Vòng 1–2 (`4/6` lượt), độ lệch xác suất chỉ dồn trên nhóm nhỏ `Gear/RPM` nên JS trung bình trên toàn 2,000 mẫu chưa vượt ngưỡng `0.02`, khiến 1 client đầu độc lọt vào FedAvg 2 vòng đầu trước khi bị bắt ở Vòng 3. Điều này cho thấy giai đoạn hiệu chỉnh ngưỡng tiếp theo cần bổ sung điều kiện **`max_per_class_fnr_increase`** trên probe 5 lớp thay vì chỉ dựa vào JS / Macro-F1 trung bình toàn cục.

---

## 5. Giới hạn phương pháp và ranh giới không tuyên bố quá mức

1. **Sổ cái mô phỏng, chưa phải Fabric production:** Toàn bộ 44 kịch bản chạy trên `blockchain.simulator.PermissionedHashLedger` (`blockchain_simulator_v1`). Không suy diễn sang độ trễ đồng thuận Raft/PBFT hay chi phí mạng Hyperledger Fabric thực tế (thuộc phạm vi `W10-C3`/`W10-C4`).
2. **Ngưỡng L2/L3 là đề xuất thực nghiệm (`PENDING_MENTOR`):** Các ngưỡng `0.25 / 0.85 / 0.50 / 0.02` kế thừa từ W08-A2 chưa phải chuẩn phê duyệt cuối của Mentor hay vận hành thực tế trên CAN-Bus ô tô.
3. **Quy mô huấn luyện cục bộ:** Mỗi client dùng `512` mẫu Train (`2,560 / 70,923 = 3.61%`), `1` local epoch/vòng trong `3` vòng trên CPU nhằm cô lập và kiểm chứng cơ chế bảo mật/đầu độc một cách tái lập 100%, không tuyên bố hội tụ tối ưu toàn bộ tập dữ liệu.
4. **Tính bảo toàn và không rò rỉ dữ liệu:** Toàn bộ phép đo đều thực hiện trên tập Test khóa (`15,002` mẫu); Layer 3 chỉ dùng duy nhất `val/` (`2,000` mẫu), có cơ chế fail-closed `THREE_LAYER_GATE_REQUIRES_PROBE_DATA` cấm fallback sang Test.

---

## 6. Bàn giao đầu vào cho Nhóm A (`W10-A3`, `W10-A4`, `W10-A1`)

- **Cho `W10-A3` (Ngân — Reviewer của W10-A2):** Dùng trực tiếp `results/w10_a2/w10_a2_multiround_matrix.csv` (44 dòng) và `results/w10_a2/w10_a2_per_round_trajectory.csv` (132 dòng) để dựng bảng đối chiếu With/Without Verify, biểu đồ quỹ đạo 3 vòng (Compounding Degradation & Trimmed Mean Breakdown) và phân tích giới hạn.
- **Cho `W10-A4` (Nhi):** Dùng cặp đối chứng `transit_exp_1of5_{no_verify,l1}` vs `poison_sign_flip_1of5_{l1,l123}` và `poison_targeted_gear_rpm_1of5_l123_{strat5,prefix3}` làm bằng chứng định lượng phân biệt **Integrity Mismatch** với **Malicious-but-Valid Update**.
- **Cho `W10-A1` (Việt):** Kiểm tra các tuyên bố giới hạn trong Mục 5, xác nhận đã đóng điểm mù `W09-A1 P1-05` (`stratified_5class_val`) và đồng bộ thông điệp an toàn trước khi chốt báo cáo bảo mật GĐ3.
