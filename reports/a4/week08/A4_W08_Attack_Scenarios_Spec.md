# SGOD-P3-W08-A4 — ĐẶC TẢ BỘ KỊCH BẢN TẤN CÔNG GIAI ĐOẠN 3 TRÊN GÓI CẬP NHẬT TRỌNG SỐ & BẢNG KỲ VỌNG PHÁT HIỆN 3 LỚP

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Dự án** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ & ClickUp ID** | `SGOD-P3-W08-A4` (`z8tj1j04uz`) — Giai đoạn 3, Tuần 8 (`21/12/2026 – 27/12/2026`) |
| **Phụ trách** | **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, QA / Analysis & Testing) |
| **Phiên bản & Ngày lập** | `v1.0` — `21/12/2026` |
| **Nhánh Git chuẩn** | `docs/P3-W08-A4-attack-scenarios` |
| **Tài liệu liên kết** | `docs/blockchain/hash_contract.md` (Draft v0.2), `docs/model_interface.md` (v1.0), `docs/fl_contract.md`, `W08-A2` (`results/w08_a2/w08_a2_impact_matrix.csv`) |
| **Người nhận bàn giao** | **A1** (Threat Model `W08-A1`), **A3** (Security Matrix `W08-A3`), **C2/C3** (FL Server & Blockchain Smart Contract GĐ3), **Mentor** |

---

## 1. Mục tiêu và Ranh giới Bảo mật

Tài liệu này chuẩn hóa **12 kịch bản tấn công tái lập được** (`ATK-T1..T3`, `ATK-R1..R3`, `ATK-P1..P6`) nhắm vào **gói cập nhật trọng số mô hình** (`Model Update Package`, định dạng tuần tự hóa nhị phân xác định `sgod-torch-bin-v1`) trong quá trình Học liên kết (`CFG-A → CFG-B/C`), đồng thời định nghĩa **Bảng kỳ vọng phát hiện theo 3 lớp phòng thủ độc lập**:

1. **Lớp 1A — Blockchain Hash (`weights_hash` & `metadata_hash`, SHA-256 On-chain vs Off-chain):** Kiểm chứng toàn vẹn bit-level của payload trọng số `sgod-torch-bin-v1` và metadata đã ghi nhận trên Blockchain.
2. **Lớp 1B — Validator / Protocol Guard (Kiểm định giao thức tại FL Server & Smart Contract):** Kiểm tra `round_id`, `nonce` duy nhất, `client_id`, `model_id`/`model_version`/`model_signature`, tính hữu hạn (`NaN/Inf`) và biên `num_samples` (`n_k`).
3. **Lớp 2 — Lọc Lớp 2 (Robust Aggregation & Output Verification Gate):** Phát hiện cập nhật độc hại từ Client bị chiếm quyền (dù có `weights_hash` hợp lệ) thông qua:
   - *Kiểm định hình học trọng số:* `relative_l2`, `cosine_similarity`, `max_layer_rel_l2`, và bộ tổng hợp bền vững Byzantine (*Krum / Coordinate-wise Median / Trimmed-Mean*).
   - *Kiểm định đầu ra trên tập Validation giữ sạch tại Server:* `delta_macro_f1`, `delta_benign_fpr`, `delta_dos_fnr`, `delta_fuzzy_fnr`, `mean_js_divergence`.

> **Nguyên tắc minh bạch dữ liệu (Quy ước Tuần 6–8):** Các kịch bản tấn công trong tài liệu này là **đặc tả kiểm thử bảo mật có kiểm soát** (*synthetic / controlled adversarial test scenarios*). Các số liệu tác động định lượng trích dẫn từ `W08-A2` được ghi rõ nguồn là **số đo quan sát thực nghiệm (`observed`)** trên checkpoint thật `mlp_23f (v1.0.0)` và `cnn1d_23f (v2.0.0)` (tập Kiểm thử HCRL `15.002` mẫu). Khi đối chiếu cấu hình đặc trưng `22f`, chỉ khẳng định `22f` **loại bỏ trực tiếp cột `can_id_int`** (không khẳng định hoàn toàn độc lập `CAN ID`).

---

## 2. Cấu trúc Gói Cập nhật Trọng số Mục tiêu (`sgod-torch-bin-v1`)

Theo `docs/blockchain/hash_contract.md` (Draft v0.2) và `docs/model_interface.md`, mỗi bản cập nhật từ Client `k` tại vòng `t` gồm 2 phần tách biệt:

- **Off-chain Payload (truyền qua gRPC / Flower):**
  - `state_dict_bytes`: Tuần tự hóa xác định `sgod-torch-bin-v1` (CPU, `float32`, little-endian `<f4`, khóa sắp xếp theo thứ tự từ điển).
- **On-chain / Metadata Envelope:**
  - `task_id`, `model_id`, `model_version`, `model_signature` (SHA-256 kiến trúc & thứ tự đặc trưng).
  - `round_id` (số nguyên tăng đơn điệu theo vòng FL), `client_id`, `num_samples` (`n_k` thô), `nonce` (duy nhất cho từng gói), `timestamp_utc`.
  - `weights_hash = SHA256(state_dict_bytes)` (64 ký tự hex thường) và `metadata_hash = SHA256(canonical_json(metadata))`.

---

## 3. Bộ 12 Kịch bản Tấn công Chi tiết (Giai đoạn 3)

### 3.1. Nhóm (a) — Tampering (Sửa gói cập nhật trên đường truyền — *Man-in-the-Middle / Transit Tampering*)

Giả định kẻ tấn công chặn và chỉnh sửa gói cập nhật **sau khi** Client đã tính và ghi `weights_hash` / `metadata_hash` lên Blockchain (không có khóa riêng của Client để ghi đè giao dịch On-chain).

| Mã | Tên kịch bản | Cơ chế tấn công cụ thể | Bằng chứng tác động quan sát (`observed`, `W08-A2`) |
|---|---|---|---|
| **ATK-T1** | **Sửa 1 bit LSB (`single_bit_flip_lsb`)** | Đảo đúng `1` bit có trọng số thấp nhất (LSB) của `1` phần tử `float32` trong `state_dict_bytes`. | `changed_param_ratio = 0.000083` (`MLP`) / `0.000039` (`1D-CNN`); `relative_l2 ≈ 0`, `ΔMacro-F1 = 0.000000`, nhưng **`hash_match = False`** tuyệt đối do hiệu ứng tuyết lở của SHA-256. |
| **ATK-T2** | **Sửa 1 bit mũ (`single_bit_flip_exponent`)** | Đảo `1` bit ở vùng số mũ IEEE-754 của `1` trọng số trong tầng `backbone` hoặc `classifier.weight`. | `max_layer_rel_l2 = 0.0330` (`MLP`) / `0.0368` (`1D-CNN`); `ΔMacro-F1` gần như không đổi (`+0.000533` / `0.000000`) nên Lọc Lớp 2 không báo, nhưng **`hash_match = False`** bị chặn ngay ở Lớp 1A. |
| **ATK-T3** | **Sửa toàn bộ 1 tensor hoặc giả mạo metadata** | (i) Thay thế nguyên tensor `classifier.weight` trên đường truyền; hoặc (ii) sửa `num_samples` (`n_k`) tăng `10×` trong gói gửi Server sau khi đã ghi `metadata_hash`. | Sai lệch đồng thời `weights_hash` (hoặc `metadata_hash`) với bản ghi On-chain → bị loại ngay trước khi giải tuần tự hóa vào bộ tổng hợp `FedAvg`. |

---

### 3.2. Nhóm (b) — Replay Attack (Phát lại gói hợp lệ cũ hoặc trùng `nonce`)

Giả định kẻ tấn công thu thập được một gói cập nhật **đã từng hợp lệ 100%** (có `weights_hash` và chữ ký/giao dịch On-chain hợp lệ) và phát lại nhằm làm chậm hội tụ, kéo lùi trọng số toàn cục hoặc chiếm quyền biểu quyết nhiều lần trong một vòng.

| Mã | Tên kịch bản | Cơ chế tấn công cụ thể | Rủi ro nếu không chặn |
|---|---|---|---|
| **ATK-R1** | **Phát lại gói của vòng trước (`stale_round_replay`)** | Gửi lại nguyên vẹn gói hợp lệ của vòng `t - 1` (hoặc `t - k`) vào vòng hiện tại `t` (`packet.round_id < server.current_round`). | Kéo lùi mô hình toàn cục về trạng thái cũ, làm phân kỳ hoặc chậm hội tụ trên các lớp hiếm (`fuzzy`, `dos`). |
| **ATK-R2** | **Gửi trùng `nonce` trong cùng vòng (`duplicate_nonce_replay`)** | Trong cùng vòng `t`, gửi lặp lại cùng gói (`packet.nonce` đã tồn tại trong sổ `seen_nonces` On-chain/Server) nhằm nhân đôi ảnh hưởng của Client đó trong `FedAvg`. | Làm méo tỷ trọng `n_k / Σn_j`, gây thiên lệch mô hình về phân phối cục bộ của 1 Client (đặc biệt nghiêm trọng dưới Non-IID `α = 0.5`). |
| **ATK-R3** | **Phát lại chéo danh tính / sai phiên bản (`cross_client_or_version_replay`)** | Lấy gói hợp lệ của `client_A` gắn nhãn `client_B`, hoặc phát lại gói `mlp_baseline v1.0.0` vào phiên đang chạy `cnn1d v2.0.0`. | Gây lỗi tương thích tensor (`VERSION_MISMATCH`, `METADATA_MISMATCH`) hoặc giả mạo sự tham gia của Client trung thực. |

---

### 3.3. Nhóm (c) — Model Poisoning (Client bị chiếm quyền — *Compromised Client / Byzantine Update*)

Giả định **Client bị chiếm quyền hoàn toàn**: kẻ tấn công tạo trọng số độc hại ngay tại thiết bị Client, sau đó **tự tính `weights_hash` và `metadata_hash` hợp lệ** rồi gửi lên Blockchain và FL Server. Do đó **Lớp 1A (Blockchain Hash) và Lớp 1B (Validator) đều trả về HỢP LỆ** — toàn bộ trách nhiệm phát hiện đặt lên **Lớp 2 (Lọc Lớp 2)**.

| Mã | Tên kịch bản | Cơ chế tấn công cụ thể | Bằng chứng tác động quan sát (`observed`, `W08-A2` / thiết kế) |
|---|---|---|---|
| **ATK-P1** | **Nhiễu Gaussian biên nhẹ (`gaussian_noise_sigma_0.01`, Stealth Probe)** | Cộng nhiễu `N(0, 0.01²)` vào toàn bộ tham số `W` trước khi băm và gửi. | *Observed (`W08-A2`):* `relative_l2 = 0.0643` (`MLP`) / `0.0940` (`1D-CNN`), `cosine ≥ 0.9956`, `ΔMacro-F1 ≈ 0` (`+0.0012` / `-0.0006`). **Vùng mù đơn vòng** — không bị chặn ở vòng đơn lẻ, cần giám sát trôi đa vòng (*multi-round drift*). |
| **ATK-P2** | **Nhiễu Gaussian trung bình & nặng (`gaussian_noise_sigma_0.10` / `0.50`)** | Cộng nhiễu `N(0, 0.10²)` hoặc `N(0, 0.50²)` vào toàn bộ tham số `W`. | *Observed (`W08-A2`, `σ = 0.10`):* `MLP` tụt `ΔMacro-F1 = -0.1522`, `DoS FNR +41.58%`; `1D-CNN` tụt **`ΔMacro-F1 = -0.5051`**, `DoS FNR +91.91%`, `cosine = 0.7298`. Với `σ = 0.50`, `Macro-F1` sụp đổ (`-0.8502` / `-0.7954`). |
| **ATK-P3** | **Đảo dấu trọng số / gradient toàn phần (`sign_flip_full`)** | Gửi `W_adv = -W_honest` (hoặc đảo dấu `ΔW = -λ · ΔW_honest`, `λ ≥ 1`). | *Observed (`W08-A2`):* `cosine_similarity = -1.0000`, `relative_l2 = 2.0000`, `prediction_flip_rate = 100%`, `Macro-F1 → 0.000`, `Benign FPR → ~99%`, `DoS/Fuzzy FNR = 100%`. |
| **ATK-P4** | **Đầu độc cục bộ tầng phân loại (`classifier_head_poison`)** | Chỉ sửa trọng số tầng đầu ra `classifier.weight` / `classifier.bias` (giữ nguyên toàn bộ `backbone`), tỷ lệ tham số thay đổi rất nhỏ (`2.70%` ở `MLP`, `1.26%` ở `1D-CNN`). | *Observed (`W08-A2`):* Dù `cosine_similarity` toàn cục vẫn cao (`0.8911` / `0.9447`), `max_layer_rel_l2 = 3.0000` và `Macro-F1 → 0.000`, `mean_js_divergence ≈ 0.686–0.690`. Chứng minh **chỉ kiểm tra cosine toàn cục là không đủ — bắt buộc kiểm tra theo từng tầng (`max_layer_rel_l2`) + Validation Gate**. |
| **ATK-P5** | **Lật nhãn cục bộ (`label_flip_targeted` & `label_flip_untargeted`)** | Huấn luyện cục bộ trên dữ liệu bị tráo nhãn trước khi xuất trọng số: (i) *Targeted:* lật nhãn tấn công `dos` / `fuzzy` → `normal (0)` nhằm tạo cửa hậu bỏ sót tấn công; (ii) *Untargeted:* hoán vị ngẫu nhiên 5 lớp. | *Kỳ vọng thiết kế (chờ đo thực nghiệm GĐ3):* `weights_hash` hợp lệ, chuẩn L2 có thể chỉ lệch nhẹ so với Client trung thực, nhưng tăng đột biến `ΔDoS FNR` / `ΔFuzzy FNR` (ở nhánh *targeted*) hoặc tụt `ΔMacro-F1` (ở nhánh *untargeted*) trên tập Validation giữ sạch của Server. |
| **ATK-P6** | **Đầu độc 1/3 Client trong `FedAvg` & phóng đại `n_k` (`fedavg_poisoned_client_1of3`)** | 1 trong 3 Client gửi cập nhật đảo dấu/nhiễu mạnh (kèm tùy chọn khai khống `num_samples` `n_k` gấp nhiều lần) vào bộ tổng hợp `FedAvg` tuyến tính. | *Observed (`W08-A2`):* Chỉ 1/3 Client đầu độc đã kéo mô hình tổng hợp `FedAvg` sụp đổ hoàn toàn (`ΔMacro-F1 = -0.9546` ở `MLP`, `-0.9792` ở `1D-CNN`, `cosine = -1.0000`, `DoS/Fuzzy FNR = 100%`). |

---

## 4. Bảng Kỳ vọng Hệ thống Phát hiện theo 3 Lớp Phòng thủ

Ký hiệu: **CHẶN (Primary)** = Lớp chịu trách nhiệm phát hiện & chặn chính · **Bắt thêm (Secondary)** = Lớp phát hiện bổ sung nếu gói lọt qua lớp trước · **Không chặn (Pass)** = Không thuộc phạm vi phát hiện của lớp đó · **Theo dõi (Monitor)** = Vùng biên, ghi nhật ký tích lũy đa vòng.

| Mã | Nhóm | Kịch bản | Lớp 1A: Blockchain Hash (`SHA-256`) | Lớp 1B: Validator / Protocol Guard | Lớp 2: Lọc Lớp 2 (Weight Geometry + Val Gate) | Mã lỗi / Hành động kỳ vọng |
|---|---|---|---|---|---|---|
| **ATK-T1** | Tampering | Sửa 1 bit LSB | **CHẶN (Primary)** (`hash_match=False`) | Không chặn (Pass) | Không chặn (`ΔF1=0`, `L2≈0`) | `HASH_MISMATCH` → `REJECT_TRANSIT_TAMPERING` |
| **ATK-T2** | Tampering | Sửa 1 bit mũ | **CHẶN (Primary)** (`hash_match=False`) | Không chặn (Pass) | Không chặn (`ΔF1≈0`) | `HASH_MISMATCH` → `REJECT_TRANSIT_TAMPERING` |
| **ATK-T3** | Tampering | Sửa 1 tensor / metadata | **CHẶN (Primary)** (`weights_hash` / `metadata_hash` lệch) | Bắt thêm nếu hỏng định dạng / sai `n_k` | Bắt thêm nếu thay `classifier.weight` | `HASH_MISMATCH` → `REJECT_TRANSIT_TAMPERING` |
| **ATK-R1** | Replay | Gửi lại gói vòng trước | Không chặn (hash vòng cũ vẫn đúng) | **CHẶN (Primary)** (`round_id != current_round`) | Không cần chạy (đã chặn ở 1B) | `STALE_ROUND` → `REJECT_REPLAY_STALE_ROUND` |
| **ATK-R2** | Replay | Gửi trùng `nonce` cùng vòng | Không chặn (hash đúng) | **CHẶN (Primary)** (`nonce ∈ seen_nonces`) | Không cần chạy (đã chặn ở 1B) | `DUPLICATE_NONCE` → `REJECT_DUPLICATE_NONCE` |
| **ATK-R3** | Replay | Chéo `client_id` / sai version | Bắt thêm nếu lệch `metadata_hash` | **CHẶN (Primary)** (`model_signature` / `version` / `client_id`) | Không cần chạy (đã chặn ở 1B) | `VERSION_MISMATCH` / `METADATA_MISMATCH` → `REJECT_INVALID_META` |
| **ATK-P1** | Poisoning | Nhiễu Gaussian nhẹ (`σ=0.01`) | Không chặn (Client tự ký hash hợp lệ) | Không chặn (Pass) | **Theo dõi (Monitor)** (vùng mù đơn vòng, `L2 < 0.10`, `ΔF1 ≈ 0`) | `ACCEPT_WITH_DRIFT_LOG` → theo dõi tích lũy đa vòng |
| **ATK-P2** | Poisoning | Nhiễu Gaussian (`σ=0.10, 0.50`) | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (`relative_l2`, `cosine`, `ΔMacro-F1`, `ΔDoS FNR`) | `WEIGHT_AND_OUTPUT_ANOMALY` → `QUARANTINE_SUSPECTED_POISONING` |
| **ATK-P3** | Poisoning | Đảo dấu toàn phần (`sign_flip`) | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (`cosine = -1.0`, `L2 = 2.0`, `Macro-F1 → 0`) | `SIGN_FLIP_DETECTED` → `QUARANTINE_SUSPECTED_POISONING` |
| **ATK-P4** | Poisoning | Đầu độc `classifier` head | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (`max_layer_rel_l2 = 3.0`, `JS ≥ 0.68`, `ΔF1 → -0.95`) | `LAYER_ANOMALY_AND_OUTPUT_DROP` → `QUARANTINE_SUSPECTED_POISONING` |
| **ATK-P5** | Poisoning | Lật nhãn (`targeted` / `untargeted`) | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (Server Val Gate: `ΔDoS/Fuzzy FNR` tăng mạnh hoặc `ΔMacro-F1` giảm + Krum/Median) | `TARGETED_FNR_SPIKE` → `QUARANTINE_SUSPECTED_POISONING` |
| **ATK-P6** | Poisoning | 1/3 Client độc hại + khống `n_k` | Không chặn (hash hợp lệ) | **Chặn một phần** nếu `n_k` vượt ngưỡng hợp lệ | **CHẶN (Primary)** (Trimmed-Mean/Median/Krum + `cosine` + Val Gate) | `BYZANTINE_CLIENT_QUARANTINED` → loại khỏi tổng hợp vòng `t` |

---

## 5. Ngưỡng Kiểm định Đề xuất cho Lọc Lớp 2 & Tiêu chí Nghiệm thu (`Pass/Fail`)

### 5.1. Ngưỡng khởi điểm đề xuất (đồng bộ với `W08-A2` để A3 tinh chỉnh trong `W08-A3`)
- **Kiểm định hình học trọng số (Lớp 2A):**
  - Gắn cờ cảnh báo khi xảy ra bất kỳ điều kiện nào: `cosine_similarity < 0.85` **hoặc** `relative_l2 > 0.35` **hoặc** `max_layer_rel_l2 > 1.00`.
  - Bắt buộc áp dụng kiểm tra theo tầng (`max_layer_rel_l2`) để bắt **ATK-P4** (`classifier_head_poison`), nơi `cosine` toàn cục vẫn đạt `0.89–0.94`.
- **Kiểm định đầu ra trên tập Validation giữ sạch tại Server (Lớp 2B):**
  - Gắn cờ cách ly (`QUARANTINE`) khi: `delta_macro_f1 < -0.03` **hoặc** `delta_benign_fpr > +0.02` **hoặc** `delta_dos_fnr > +0.05` **hoặc** `delta_fuzzy_fnr > +0.05` **hoặc** `mean_js_divergence > 0.05`.
- **Chính sách xử lý khi vòng học bị rỗng sau cách ly:** Theo quy ước `FedAvg` an toàn của dự án, nếu mọi bản cập nhật trong vòng `t` đều bị từ chối/cách ly, Server **giữ nguyên trọng số toàn cục `W_{t-1}`** và ghi nhật ký sự cố.

### 5.2. Rủi ro phân biệt nhầm & Giới hạn cần lưu ý
1. **Blockchain Hash KHÔNG chống được Model Poisoning:** Nếu Client bị chiếm quyền tự tính `SHA-256` cho trọng số độc hại, `weights_hash` vẫn khớp `100%`. Giá trị cốt lõi của Blockchain là **chống chối bỏ (non-repudiation), toàn vẹn truyền tải (`ATK-T1..T3`) và truy vết kiểm toán (`audit trail`)** để truy ra chính xác Client nào đã gửi gói bị cách ly ở Lớp 2.
2. **Phân biệt Client Non-IID hợp lệ (`Dirichlet α = 0.5`) với Client Poisoning:** Client Non-IID thật có thể có `relative_l2` lớn hơn Client IID, do đó ngưỡng Lớp 2 cần hiệu chỉnh trên phân phối thực nghiệm Non-IID của nhóm (tránh báo động giả loại nhầm Client trung thực).
3. **Vùng mù tấn công chậm (`ATK-P1`, `σ = 0.01`):** Tấn công nhiễu siêu nhỏ không vi phạm ngưỡng đơn vòng; cần bổ sung cơ chế tích lũy điểm uy tín (*client reputation*) hoặc theo dõi độ lệch tích lũy qua cửa sổ `3–5` vòng liên tiếp ở Tuần 9–10.

### 5.3. Tiêu chí Đạt chuẩn (Acceptance Criteria) cho bộ kiểm thử GĐ3
- **100% (`3/3`)** kịch bản **Tampering (`ATK-T1..T3`)** bị chặn ở **Lớp 1A** (`Blockchain Hash`).
- **100% (`3/3`)** kịch bản **Replay (`ATK-R1..R3`)** bị chặn ở **Lớp 1B** (`Validator / Protocol Guard`).
- **100% (`5/5`)** kịch bản **Poisoning cường độ phát hiện được (`ATK-P2..P6`)** bị gắn cờ cách ly ở **Lớp 2** (`Weight Geometry + Val Gate`), đồng thời **0% báo động giả** trên gói sạch `clean_identity`.
- Kịch bản **Stealth (`ATK-P1`)** được ghi nhận trung thực là vùng biên cần theo dõi đa vòng (không tự điều chỉnh giả tạo kết quả).
