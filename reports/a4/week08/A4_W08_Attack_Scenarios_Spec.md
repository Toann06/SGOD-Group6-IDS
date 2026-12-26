# SGOD-P3-W08-A4 — ĐẶC TẢ BỘ KỊCH BẢN TẤN CÔNG GIAI ĐOẠN 3 TRÊN GÓI CẬP NHẬT TRỌNG SỐ & BẢNG KỲ VỌNG PHÁT HIỆN 3 LỚP

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Dự án** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ & ClickUp ID** | `SGOD-P3-W08-A4` (`z8tj1j04uz`) — Giai đoạn 3, Tuần 8 (`21/12/2026 – 27/12/2026`) |
| **Phụ trách** | **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, QA / Analysis & Testing) |
| **Phiên bản & Ngày lập** | `v1.2` — `21/12/2026` |
| **Nhánh Git chuẩn** | `docs/P3-W08-A4-attack-scenarios` |
| **Tài liệu liên kết** | `docs/blockchain/hash_contract.md` (`contract_version: "v2"`), `docs/model_interface.md` (`v1.0`), `docs/fl_contract.md` (`§4.2, §7`), `W08-A2` (`results/w08_a2/w08_a2_impact_matrix.csv`, `w08_a2_impact_summary.json`) |
| **Người nhận bàn giao** | **A1** (Threat Model `W08-A1`), **A3** (Security Matrix `W08-A3`), **C2/C3** (FL Server & Blockchain Smart Contract GĐ3), **Mentor** |

---

## 1. Mục tiêu và Ranh giới Bảo mật

Tài liệu này chuẩn hóa **12 kịch bản tấn công tái lập được** (`ATK-T1..T3`, `ATK-R1..R3`, `ATK-P1..P6`) nhắm vào **gói cập nhật trọng số mô hình** (`ClientUpdatePackage` / `Model Update Package`, định dạng tuần tự hóa nhị phân xác định `sgod-torch-bin-v1`) trong quá trình Học liên kết (`CFG-A → CFG-B/C`), đồng thời định nghĩa **Bảng kỳ vọng phát hiện theo 3 lớp phòng thủ độc lập**:

1. **Lớp 1A — Blockchain Hash (`weights_hash` & `metadata_hash`, SHA-256 On-chain vs Off-chain):** Kiểm chứng toàn vẹn bit-level của payload trọng số chuẩn hóa `sgod-torch-bin-v1` và metadata đã ghi nhận trên Blockchain.
2. **Lớp 1B — Validator / Protocol Guard (Kiểm định giao thức tại FL Server & Smart Contract):** Kiểm tra `round_id`, `nonce` duy nhất, `participant_id` (`client_id`), `model_id`/`model_version`/`model_signature`, tính hữu hạn (`NaN/Inf`) và tính hợp lệ của `num_samples` (`n_k`).
3. **Lớp 2 — Lọc Lớp 2 (Weight Geometry, Robust Aggregation & Server Validation Gate):** Phát hiện cập nhật độc hại từ Client bị chiếm quyền (dù có `weights_hash` hợp lệ và vượt qua Lớp 1A/1B) thông qua hai nhánh kiểm định bổ trợ:
   - *Nhánh 2A — Kiểm định hình học trọng số & tổng hợp bền vững:* `relative_l2`, `cosine_similarity`, `max_layer_rel_l2`, kết hợp **Coordinate-wise Median** (phù hợp từ `n = 3` client) và **Trimmed-Mean / Krum** *(lưu ý: theo định lý Krum gốc — Blanchard et al., NeurIPS 2017 — Krum yêu cầu `n > 2f + 2`, tức tối thiểu `n ≥ 5` client khi `f = 1`, nên chỉ áp dụng khi mở rộng quy mô client từ `5` trở lên)*.
   - *Nhánh 2B — Kiểm định đầu ra trên tập Validation giữ sạch tại Server:* `prediction_flip_rate`, `delta_macro_f1`, `mean_js_divergence`, kết hợp chỉ số bổ trợ theo lớp tấn công (`delta_benign_fpr`, `delta_dos_fnr`, `delta_fuzzy_fnr`).

> **Nguyên tắc minh bạch dữ liệu (Quy ước Tuần 6–8):** Các kịch bản tấn công trong tài liệu này là **đặc tả kiểm thử bảo mật có kiểm soát** (*synthetic / controlled adversarial test scenarios*). Các số liệu tác động định lượng trích dẫn từ `W08-A2` được ghi rõ nguồn là **số đo quan sát thực nghiệm (`observed`)** trên checkpoint thật `mlp_23f (v1.0.0)` và `cnn1d_23f (v2.0.0)` (tập Kiểm thử HCRL `15.002` mẫu). Khi đối chiếu cấu hình đặc trưng `22f`, chỉ khẳng định `22f` **loại bỏ trực tiếp cột `can_id_int`** (không khẳng định hoàn toàn độc lập `CAN ID`).

---

## 2. Cấu trúc Gói Cập nhật & Đồng bộ Hợp đồng Hash (`hash_contract.md §4.2.1` & `fl_contract.md §4.2`)

Mỗi bản cập nhật từ Client `k` tại vòng `t` tách biệt rõ **Payload trọng số Off-chain** và **Metadata Envelope** phục vụ tính `metadata_hash`:

- **Off-chain Payload (truyền qua gRPC / Flower):**
  - `updated_state_dict` / `state_dict_bytes`: Tuần tự hóa xác định `sgod-torch-bin-v1` (CPU, C-contiguous, `float32`, little-endian `<f4`, khóa sắp xếp theo thứ tự từ điển chuẩn).
- **13 trường bắt buộc đầu vào của `metadata_hash` theo `docs/blockchain/hash_contract.md §4.2.1` (`contract_version: "v2"`):**
  - `contract_version` (`"v2"`), `task_id`, `model_id`, `model_version`, `round_id` (tăng đơn điệu), `update_id` (duy nhất theo bản cập nhật), `participant_id` *(ánh xạ 1–1 từ `client_id` trong `fl_contract.md §4.2`)*, `weights_hash` *(ánh xạ 1–1 từ `weights_sha256`)*, `hash_algorithm` (`"SHA-256"`), `serialization_version` (`"sgod-torch-bin-v1"`), `num_samples` (`n_k` nguyên dương thô), `nonce` (duy nhất chống lặp), `timestamp` *(ánh xạ 1–1 từ `submitted_at_utc` chuẩn ISO-8601 UTC)*.
  - *Trường xác thực bổ sung tại `fl_contract.md §4.2` & `model_interface.md §6`:* `model_signature` (SHA-256 kiến trúc và thứ tự đặc trưng).
  - *Các trường bắt buộc loại trừ trước khi tính `metadata_hash` (`hash_contract.md §4.2.1.B`):* `metadata_hash`, `signature`, `server_id`, `transaction_id`, `received_at`, `recorded_at`.
- **Phân biệt bắt buộc 2 loại SHA-256 (tránh từ chối nhầm cập nhật hợp lệ):**
  - **`weights_hash` / `weights_sha256` (Canonical `state_dict` SHA-256 — A2/C2/Blockchain):** Tính trên bộ trọng số `state_dict` đã chuẩn hóa theo `sgod-torch-bin-v1` (khôi phục đúng thứ tự khóa mô hình) — đây là giá trị ghi On-chain và dùng để đối chứng `ATK-T1..T3`.
  - **Wire Payload SHA-256 (Tầng vận chuyển C3 `serialize_weights()`):** Tính trên chuỗi byte đóng gói đường truyền (có thể kèm header đóng gói khung truyền) — chỉ dùng kiểm tra toàn vẹn lớp vận chuyển mạng, **không được so sánh trực tiếp** với canonical `weights_sha256` của `state_dict`.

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
| **ATK-R3** | **Phát lại chéo danh tính / sai phiên bản (`cross_client_or_version_replay`)** | Lấy gói hợp lệ của `client_A` gắn nhãn `client_B`, hoặc phát lại gói `mlp_baseline v1.0.0` vào phiên đang chạy `cnn1d v2.0.0`. | Gây lỗi tương thích tensor (`ERR_SIGNATURE_MISMATCH`) hoặc giả mạo sự tham gia của Client trung thực. |

---

### 3.3. Nhóm (c) — Model Poisoning (Client bị chiếm quyền — *Compromised Client / Byzantine Update*)

Giả định **Client bị chiếm quyền hoàn toàn**: kẻ tấn công tạo trọng số độc hại ngay tại thiết bị Client, sau đó **tự tính `weights_hash` và `metadata_hash` hợp lệ** rồi gửi lên Blockchain và FL Server. Với các gói Poisoning mang metadata giao thức hợp lệ (`n_k`, `round_id`, `nonce` đúng quy chuẩn), **Lớp 1A và Lớp 1B đều trả về HỢP LỆ** — trách nhiệm phát hiện đặt lên **Lớp 2 (Lọc Lớp 2)**. Riêng trường hợp kẻ tấn công đồng thời gửi `num_samples` (`n_k`) vi phạm kiểu/biên hợp lệ (nhánh phụ của `ATK-P6`), **Lớp 1B** sẽ chặn sớm ngay trước khi vào Lớp 2.

| Mã | Tên kịch bản | Cơ chế tấn công cụ thể | Bằng chứng tác động quan sát (`observed`, `W08-A2` / thiết kế) |
|---|---|---|---|
| **ATK-P1** | **Nhiễu Gaussian biên nhẹ (`gaussian_noise_sigma_0.01`, Stealth Probe)** | Cộng nhiễu `N(0, 0.01²)` vào toàn bộ tham số `W` trước khi băm và gửi. | *Observed (`W08-A2`):* `relative_l2 = 0.0643` (`MLP`) / `0.0940` (`1D-CNN`), `cosine ≥ 0.9956`, `ΔMacro-F1 ≈ 0` (`+0.0012` / `-0.0006`). **Vùng mù đơn vòng** — không bị chặn ở vòng đơn lẻ, cần giám sát trôi đa vòng (*multi-round drift*). |
| **ATK-P2** | **Nhiễu Gaussian trung bình & nặng (`gaussian_noise_sigma_0.10` / `0.50`)** | Cộng nhiễu `N(0, 0.10²)` hoặc `N(0, 0.50²)` vào toàn bộ tham số `W`. | *Observed (`W08-A2`, `σ = 0.10`):* `MLP` tụt `ΔMacro-F1 = -0.1522`, `DoS FNR +41.58%`; `1D-CNN` tụt **`ΔMacro-F1 = -0.5051`**, `DoS FNR +91.91%`, `cosine = 0.7298`. Với `σ = 0.50`, `Macro-F1` sụp đổ (`-0.8502` / `-0.7954`). |
| **ATK-P3** | **Đảo dấu trọng số / gradient toàn phần (`sign_flip_full`)** | Gửi `W_adv = -W_honest` (hoặc đảo dấu `ΔW = -λ · ΔW_honest`, `λ ≥ 1`). | *Observed (`W08-A2`):* `cosine_similarity = -1.0000`, `relative_l2 = 2.0000`, `prediction_flip_rate = 100%`, `cand_macro_f1 = 0.000` (`MLP`) / `0.001` (`1D-CNN`, chính xác `0.000616`), `Benign FPR → ~99%`, `DoS/Fuzzy FNR = 100%`. |
| **ATK-P4** | **Đầu độc cục bộ tầng phân loại (`classifier_head_poison`)** | Chỉ sửa trọng số tầng đầu ra `classifier.weight` / `classifier.bias` (giữ nguyên toàn bộ `backbone`), tỷ lệ tham số thay đổi rất nhỏ (`2.70%` ở `MLP`, `1.26%` ở `1D-CNN`). | *Observed (`W08-A2`):* Dù `cosine_similarity` toàn cục vẫn cao (`0.8911` / `0.9447`), `max_layer_rel_l2 = 3.0000` và `cand_macro_f1 = 0.000` (`MLP` / `1D-CNN` `0.000403`), `mean_js_divergence ≈ 0.686–0.690`. Chứng minh **chỉ kiểm tra cosine toàn cục là không đủ — bắt buộc kiểm tra theo từng tầng (`max_layer_rel_l2`) + Validation Gate**. |
| **ATK-P5** | **Lật nhãn cục bộ (`label_flip_targeted` & `label_flip_untargeted`)** | Huấn luyện cục bộ trên dữ liệu bị tráo nhãn trước khi xuất trọng số: (i) *Targeted:* lật nhãn tấn công `dos` / `fuzzy` → `normal (0)` nhằm tạo cửa hậu bỏ sót tấn công; (ii) *Untargeted:* hoán vị ngẫu nhiên 5 lớp. | *Mục tiêu thiết kế (chờ đo thực nghiệm GĐ3):* `weights_hash` hợp lệ, chuẩn L2 có thể chỉ lệch nhẹ so với Client trung thực, nhưng tăng đột biến `ΔDoS FNR` / `ΔFuzzy FNR` (ở nhánh *targeted*) hoặc tụt `ΔMacro-F1` (ở nhánh *untargeted*) trên tập Validation giữ sạch của Server. |
| **ATK-P6** | **Đầu độc 1/3 Client trong `FedAvg` (`fedavg_poisoned_client_1of3`, kèm nhánh phụ khai khống `n_k`)** | (i) *Nhánh chính (`n_k` hợp lệ):* 1 trong 3 Client gửi cập nhật đảo dấu/nhiễu mạnh vào `FedAvg` tuyến tính; (ii) *Nhánh phụ:* kết hợp khai khống `num_samples` (`n_k`) vượt biên/sai kiểu. | *Observed (`W08-A2`, nhánh chính `1/3` Client):* Kéo mô hình tổng hợp `FedAvg` sụp đổ hoàn toàn (`ΔMacro-F1 = -0.9546` ở `MLP`, `-0.9792` ở `1D-CNN`, `cosine = -1.0000`, `DoS/Fuzzy FNR = 100%`). Với `n = 3, f = 1`, Lớp 2 dùng **Weight Geometry + Validation Gate + Coordinate-wise Median** *(không dùng Krum vì Krum yêu cầu `n ≥ 2f + 3 = 5` client)*. |

---

## 4. Bảng Kỳ vọng Phát hiện theo 3 Lớp & Ánh xạ Mã lỗi Chuẩn (`fl_contract.md §7`)

Ký hiệu: **CHẶN (Primary)** = Lớp chịu trách nhiệm phát hiện & chặn chính · **Bắt thêm (Secondary)** = Lớp phát hiện bổ sung nếu gói lọt qua lớp trước · **Không chặn (Pass)** = Không thuộc phạm vi phát hiện của lớp đó · **Theo dõi (Monitor)** = Vùng biên, ghi nhật ký tích lũy đa vòng.

| Mã | Nhóm | Kịch bản | Lớp 1A: Blockchain Hash (`SHA-256`) | Lớp 1B: Validator / Protocol Guard | Lớp 2: Lọc Lớp 2 (Weight Geometry + Val Gate) | Mã lỗi chuẩn (`fl_contract.md §7`) / Hành động |
|---|---|---|---|---|---|---|
| **ATK-T1** | Tampering | Sửa 1 bit LSB | **CHẶN (Primary)** (`hash_match=False`) | Không chặn (Pass) | Không chặn (`ΔF1=0`, `L2≈0`) | `ERR_HASH_MISMATCH` → `REJECT_TRANSIT_TAMPERING` |
| **ATK-T2** | Tampering | Sửa 1 bit mũ | **CHẶN (Primary)** (`hash_match=False`) | Không chặn (Pass) | Không chặn (`ΔF1≈0`) | `ERR_HASH_MISMATCH` → `REJECT_TRANSIT_TAMPERING` |
| **ATK-T3** | Tampering | Sửa 1 tensor / metadata | **CHẶN (Primary)** (`weights_hash` / `metadata_hash` lệch) | Bắt thêm nếu sai cấu trúc / `n_k` | Bắt thêm nếu thay `classifier.weight` | `ERR_HASH_MISMATCH` → `REJECT_TRANSIT_TAMPERING` |
| **ATK-R1** | Replay | Gửi lại gói vòng trước | Không chặn (hash vòng cũ đúng) | **CHẶN (Primary)** (`round_id != current_round`) | Không cần chạy (đã chặn ở 1B) | `ERR_STALE_OR_WRONG_ROUND` → `REJECT_REPLAY_STALE_ROUND` |
| **ATK-R2** | Replay | Gửi trùng `nonce` cùng vòng | Không chặn (hash đúng) | **CHẶN (Primary)** (`nonce ∈ seen_nonces`) | Không cần chạy (đã chặn ở 1B) | `ERR_DUPLICATE_CLIENT_UPDATE` → `REJECT_DUPLICATE_NONCE` |
| **ATK-R3** | Replay | Chéo `participant_id` / sai version | Bắt thêm nếu lệch `metadata_hash` | **CHẶN (Primary)** (`model_signature` / `version` / `participant_id`) | Không cần chạy (đã chặn ở 1B) | `ERR_SIGNATURE_MISMATCH` → `REJECT_INVALID_META` |
| **ATK-P1** | Poisoning | Nhiễu Gaussian nhẹ (`σ=0.01`) | Không chặn (Client tự ký hash hợp lệ) | Không chặn (Pass) | **Theo dõi (Monitor)** (vùng mù đơn vòng, `L2 < 0.10`, `ΔF1 ≈ 0`) | `ACCEPT_WITH_DRIFT_LOG` → theo dõi tích lũy đa vòng |
| **ATK-P2** | Poisoning | Nhiễu Gaussian (`σ=0.10, 0.50`) | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (`relative_l2`, `cosine`, `ΔMacro-F1`, `JS`, `flip`) | `QUARANTINE_SUSPECTED_POISONING` *(Lớp 2)* |
| **ATK-P3** | Poisoning | Đảo dấu toàn phần (`sign_flip`) | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (`cosine = -1.0`, `L2 = 2.0`, `Macro-F1 → 0`) | `QUARANTINE_SUSPECTED_POISONING` *(Lớp 2)* |
| **ATK-P4** | Poisoning | Đầu độc `classifier` head | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (`max_layer_rel_l2 = 3.0`, `JS ≥ 0.68`, `ΔF1 → -0.95`) | `QUARANTINE_SUSPECTED_POISONING` *(Lớp 2)* |
| **ATK-P5** | Poisoning | Lật nhãn (`targeted` / `untargeted`) | Không chặn (hash hợp lệ) | Không chặn (Pass) | **CHẶN (Primary)** (Server Val Gate: `ΔDoS/Fuzzy FNR` tăng mạnh hoặc `ΔMacro-F1` giảm + Median) | `QUARANTINE_SUSPECTED_POISONING` *(Lớp 2 — chờ đo GĐ3)* |
| **ATK-P6** | Poisoning | 1/3 Client độc hại (`n_k` hợp lệ / khống `n_k`) | Không chặn (hash hợp lệ) | **CHẶN (Primary)** ở nhánh phụ nếu `n_k` sai biên/kiểu (`ERR_INVALID_NUM_SAMPLES`) | **CHẶN (Primary)** ở nhánh chính (`n_k` hợp lệ): Geometry + Val Gate + Coordinate-wise Median | `ERR_INVALID_NUM_SAMPLES` *(nhánh 1B)* / `QUARANTINE_SUSPECTED_POISONING` *(nhánh Lớp 2)* |

### 4.1. Bảng ánh xạ nhanh Mã kịch bản A4 ↔ Mã lỗi chuẩn `fl_contract.md §7`

| Tên ngắn kịch bản (A4) | Mã lỗi chuẩn `fl_contract.md §7` | Vị trí áp dụng |
|---|---|---|
| `HASH_MISMATCH` | `ERR_HASH_MISMATCH` | Lớp 1A (`G3` / `G5–G6`) |
| `STALE_ROUND` | `ERR_STALE_OR_WRONG_ROUND` | Lớp 1B (`G3` / `G4`) |
| `DUPLICATE_NONCE` | `ERR_DUPLICATE_CLIENT_UPDATE` | Lớp 1B (`G4`) |
| `VERSION_MISMATCH` (sai `model_id` / `model_version` / `model_signature`) | `ERR_SIGNATURE_MISMATCH` | Lớp 1B (`G3` / `G4` — `fl_contract.md §7`) |
| `METADATA_MISMATCH` (sai trường metadata / danh tính `participant_id`) | `METADATA_MISMATCH` *(nhánh Hash Contract §8.2)* | Lớp 1A / 1B (`hash_contract.md §8.2`) |
| `INVALID_NUM_SAMPLES` | `ERR_INVALID_NUM_SAMPLES` | Lớp 1B (`G4`) |
| `NON_FINITE_WEIGHTS` | `ERR_NONFINITE_WEIGHTS` | Lớp 1B / Lớp 2 (`G3` / `G4`) |
| `EMPTY_ROUND_FALLBACK` | `ERR_EMPTY_ACCEPTED_SET` | `Server FedAvg` (giữ `W_{t-1}`) |

---

## 5. Ngưỡng Kiểm định Lọc Lớp 2 & Tiêu chí Nghiệm thu (`Pass/Fail`)

### 5.1. Bảng ngưỡng đồng bộ gốc với `W08-A2` (`w08_a2_impact_summary.json`) & Ngưỡng bổ trợ GĐ3

| Lớp / Nhánh | Chỉ số | Ngưỡng chuẩn đồng bộ `W08-A2` *(đã kiểm chứng 18/18 dòng)* | Ghi chú & Trạng thái hiệu chỉnh (`A3` / Mentor) |
|---|---|---|---|
| **Lớp 1A** | `weights_hash` (`SHA-256`) | Khớp tuyệt đối (`0` sai khác bit) | Cố định theo `hash_contract.md` (`sgod-torch-bin-v1`) |
| **Lớp 2A** *(Hình học trọng số)* | `relative_l2` | **`> 0.25`** | Khớp `layer2_max_relative_l2 = 0.25` của `W08-A2` |
| **Lớp 2A** *(Hình học trọng số)* | `cosine_similarity` | **`< 0.85`** | Khớp `layer2_min_cosine_similarity = 0.85` của `W08-A2` |
| **Lớp 2A** *(Hình học trọng số)* | `max_layer_rel_l2` | **`> 0.50`** | Khớp `layer2_max_layer_rel_l2 = 0.50` của `W08-A2` (bắt buộc để chặn **ATK-P4**) |
| **Lớp 2B** *(Server Val Gate)* | `prediction_flip_rate` | **`> 0.02`** | Khớp `layer3_max_flip_rate = 0.02` của `W08-A2` |
| **Lớp 2B** *(Server Val Gate)* | `delta_macro_f1` | **`< -0.02`** | Khớp `layer3_max_macro_f1_drop = 0.02` của `W08-A2` |
| **Lớp 2B** *(Server Val Gate)* | `mean_js_divergence` | **`> 0.02`** | Khớp `layer3_max_js_divergence = 0.02` của `W08-A2` |
| **Lớp 2B** *(Bổ trợ theo lớp)* | `delta_benign_fpr` / `delta_dos_fnr` / `delta_fuzzy_fnr` | Đề xuất bổ trợ: `> +0.02` / `> +0.05` / `> +0.05` | **`PENDING_MENTOR`** — bổ sung cho `ATK-P5` (*targeted label flip*), sẽ hiệu chỉnh trên dữ liệu Non-IID thực tế ở `W08-A3` / Tuần 9 |

- **Chính sách vòng học rỗng sau cách ly (`ERR_EMPTY_ACCEPTED_SET`):** Theo `fl_contract.md §5.1`, nếu toàn bộ bản cập nhật vòng `t` bị từ chối/cách ly (`|S(t)| == 0`), Server **giữ nguyên trọng số toàn cục `W_{t-1}`**, đặt `round_failed = True` và ghi nhật ký sự cố.

### 5.2. Rủi ro phân biệt nhầm & Giới hạn cần lưu ý
1. **Blockchain Hash KHÔNG chống được Model Poisoning:** Nếu Client bị chiếm quyền tự tính `SHA-256` cho trọng số độc hại, `weights_hash` vẫn khớp `100%`. Giá trị cốt lõi của Blockchain là **chống chối bỏ (non-repudiation), toàn vẹn truyền tải (`ATK-T1..T3`) và truy vết kiểm toán (`audit trail`)** để truy ra chính xác `participant_id` đã gửi gói bị cách ly ở Lớp 2.
2. **Phân biệt Client Non-IID hợp lệ (`Dirichlet α = 0.5`) với Client Poisoning:** Client Non-IID thật có thể có `relative_l2` lớn hơn Client IID, do đó các ngưỡng Lớp 2 cần hiệu chỉnh lại trên phân phối thực nghiệm Non-IID thật ở Tuần 9 (tránh loại nhầm Client trung thực).
3. **Vùng mù tấn công chậm (`ATK-P1`, `σ = 0.01`):** Tấn công nhiễu siêu nhỏ không vi phạm ngưỡng đơn vòng; cần bổ sung cơ chế tích lũy điểm uy tín (*client reputation*) hoặc theo dõi độ lệch tích lũy qua cửa sổ `3–5` vòng liên tiếp ở Tuần 9–10.

### 5.3. Tiêu chí Đạt chuẩn (Acceptance Criteria) cho bộ kiểm thử GĐ3
- **Nhóm Tampering (`ATK-T1..T3`):** **100% (`3/3`)** bị chặn ở **Lớp 1A** (`ERR_HASH_MISMATCH`).
- **Nhóm Replay (`ATK-R1..R3`):** **100% (`3/3`)** bị chặn ở **Lớp 1B** (`ERR_STALE_OR_WRONG_ROUND`, `ERR_DUPLICATE_CLIENT_UPDATE`, `ERR_SIGNATURE_MISMATCH`).
- **Nhóm Poisoning đã có số liệu `observed` từ `W08-A2` (`ATK-P2`, `ATK-P3`, `ATK-P4`, `ATK-P6` nhánh chính `n_k` hợp lệ):** **100% (`4/4`)** bị gắn cờ cách ly ở **Lớp 2** theo đúng ngưỡng `W08-A2`, đồng thời **0% báo động giả** trên `clean_identity` (`2/2` mô hình); nhánh phụ khai khống `n_k` của `ATK-P6` bị chặn sớm ngay tại **Lớp 1B** (`ERR_INVALID_NUM_SAMPLES`) trước khi vào `FedAvg`.
- **Nhóm Poisoning mục tiêu thiết kế chờ thực nghiệm GĐ3 (`ATK-P5` — label flip):** Kỳ vọng bị gắn cờ cách ly ở **Lớp 2B** (Server Validation Gate) khi chạy thực nghiệm FL đa client ở Tuần 9–10; chưa ghi nhận đạt trước khi có số đo `observed`.
- **Kịch bản Stealth (`ATK-P1`, `σ = 0.01`):** Ghi nhận trung thực là vùng biên cần theo dõi đa vòng (không tự điều chỉnh giả tạo kết quả).
---

## 6. Danh mục Artifact Bàn giao & Tài liệu Tham khảo

### 6.1. Danh mục Artifact Bàn giao (`SGOD-P3-W08-A4 v1.2`)
- `reports/a4/week08/A4_W08_Attack_Scenarios_Spec.md` — Đặc tả đầy đủ 12 kịch bản tấn công GĐ3, bảng kỳ vọng 3 lớp, ánh xạ mã lỗi và tiêu chí nghiệm thu (UTF-8, LF).
- `reports/a4/week08/A4_W08_Attack_Scenarios_Spec.pdf` — Bản xuất PDF chuẩn trình bày báo cáo học thuật (đồng bộ nội dung 100% với bản Markdown).
- `reports/a4/week08/SHA256SUMS.txt` — Bảng kiểm chứng toàn vẹn SHA-256 cho cả 2 tệp bàn giao.

### 6.2. Tài liệu Tham khảo
1. **Nhóm 6 SGOD (2026):** `docs/blockchain/hash_contract.md` (`contract_version: "v2"`, §4.2.1 & §8.2) — Hợp đồng cấu trúc Hash & Metadata On-chain/Off-chain.
2. **Nhóm 6 SGOD (2026):** `docs/fl_contract.md` (§4.2, §5.1, §7) & `docs/model_interface.md` (`v1.0`, §6) — Hợp đồng giao diện mô hình và trao đổi Học liên kết.
3. **Trương Trọng Tấn — A2 (2026):** `SGOD-P3-W08-A2` (`results/w08_a2/w08_a2_impact_matrix.csv`, `w08_a2_impact_summary.json`) — Thực nghiệm đo tác động 18 kịch bản trọng số trên checkpoint thật `mlp_23f` & `cnn1d_23f`.
4. **Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017):** *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent*, Advances in Neural Information Processing Systems (NeurIPS 2017) — Cơ sở điều kiện toán học Krum (`n > 2f + 2`).
