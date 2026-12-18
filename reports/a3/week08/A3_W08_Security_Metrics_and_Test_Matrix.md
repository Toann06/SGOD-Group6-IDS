# SGOD-P3-W08-A3 — ĐỊNH NGHĨA CHỈ SỐ KIỂM ĐỊNH BẢO MẬT GIAI ĐOẠN 3 VÀ MA TRẬN KIỂM THỬ

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P3-W08-A3` *(Giai đoạn 3 – Tuần 8, ưu tiên chuẩn hóa chỉ số & ma trận từ `21–22/12/2026`, hạn chính thức `27/12/2026`)* |
| **Owner** | **A3 — Nguyễn Thị Trúc Ngân** |
| **Nhánh Git** | `docs/P3-W08-A3-security-test-matrix` *(tách từ `main` `d7d2acf`)* |
| **Tài liệu nền đã đối chiếu** | `docs/fl_contract.md` (`v1.0.2`), `docs/model_interface.md` (`v1.0`), `docs/blockchain/hash_contract.md` (`Draft v0.2`), `reports/a1/week03/.../A1-W3-01`, `P2-W4-A4` & `P2-W5-A4` (`PR #45` đã merge vào `main` `399cb8c`, `weakness_catalog_w06.json`), `W08-A2` (`origin/feature/P3-W08-A2-weight-impact-probe` @ `4523200`), `src/fl/{validation,server,transport}.py`, `src/federated/serialization.py`, `src/integration/fl_e2e_bridge.py` |
| **Trạng thái hiện tại (`18/12/2026 22:26 +07:00`)** | **`DEFINITION_AND_MATRIX_READY_PENDING_W08_A1_A4_C3_MENTOR`** *(Định nghĩa toán học, code tính toán và bộ test đơn vị đã hoàn thiện và đã đối chiếu thêm `W08-A2` `4523200`; `W08-A1`, `W08-A4`, `W08-C3`, `C2/B3 CFG-B` chưa có trên `origin` và toàn bộ ngưỡng PASS/FAIL giữ nguyên `PENDING_MENTOR`)* |

---

## 1. Mục tiêu và Nguyên tắc Kỷ luật Bảo mật

Nhiệm vụ `SGOD-P3-W08-A3` chuẩn hóa bộ **5 nhóm chỉ số kiểm định bảo mật Giai đoạn 3** (gồm tích hợp Blockchain `CFG-B`, phòng thủ chống giả mạo/replay, đánh giá suy giảm do Poisoning và chi phí hiệu năng) cùng **Security Test Matrix (`16` kịch bản)** để liên kết đồng bộ giữa **A1 (Threat Model)**, **A4 (Kịch bản tấn công & kiểm thử biên)**, **C2 (FLServer / Aggregation)**, **C3 (Serialization / Blockchain)** và **B3 (Flower Client)**.

> [!IMPORTANT]
> **Nguyên tắc trung thực số liệu:**
> 1. **Không tự đặt ngưỡng nghiệm thu PASS/FAIL** khi Mentor và nhóm (`W08-A1`, `W08-A4`) chưa phê duyệt — mọi ngưỡng trong tài liệu này giữ trạng thái **`PENDING_MENTOR`**.
> 2. **Không tạo số liệu thực nghiệm hay log tấn công giả.** Phần cài đặt tại `src/w08_a3/security_metrics.py` trả về trạng thái `NOT_APPLICABLE_*` hoặc `PENDING_*` khi đầu vào chưa có dữ liệu thật.
> 3. **Kế thừa giới hạn bảo mật từ `C3 hash_contract.md Draft v0.2` (§11):** SHA-256 và Blockchain kiểm chứng toàn vẹn dữ liệu truyền/ghi nhận (`HMDR`, `RRR`), **không tự động phát hiện Data/Model Poisoning** đã bị đầu độc trước lúc băm; do đó bắt buộc đo riêng `ΔMacro-F1` và `ΔFNR` dưới kịch bản Poisoning.

---

## 2. Định nghĩa Chi tiết 5 Nhóm Chỉ số Kiểm định Bảo mật GD3

Toàn bộ công thức dưới đây được cài đặt xác thực tại `src/w08_a3/security_metrics.py` và kiểm định đơn vị tại `tests/w08_a3/test_w08_a3_security_metrics.py`.

### A. `SEC-M01` — Hash Mismatch Detection Rate (`HMDR`)

- **Ý nghĩa:** Tỷ lệ các bản cập nhật trọng số hoặc metadata bị sửa đổi trái phép / sai lệch mã băm SHA-256 mà hệ thống phát hiện và chặn thành công trước khi đưa vào `FedAvg` hoặc nạp vào mô hình.
- **Mục tiêu đánh giá:** Đánh giá khả năng bảo vệ tính toàn vẹn của cổng `G3` (`global_model_hash`), khung vận chuyển `C3 sgod-torch-bin-v1`, cổng `G4` (`weights_sha256`) và sổ cái Blockchain `G5–G6` (`weights_hash`, `metadata_hash`).
- **Công thức:**
  $$\mathrm{HMDR} = \frac{N_{\text{detected\_mismatch}}}{N_{\text{tampered\_total}}}$$
- **Biến đầu vào:**
  - `total_tampered_updates` (`int >= 0`): Tổng số gói cập nhật bị biến đổi trọng số, payload nhị phân hoặc metadata sau khi cam kết hash.
  - `detected_hash_mismatches` (`int`, `0 <= detected <= total`): Số gói bị từ chối với đúng mã lỗi toàn vẹn (`WEIGHTS_HASH_MISMATCH`, `ERR_HASH_MISMATCH`, `METADATA_HASH_MISMATCH`, hoặc `SerializationError`).
- **Đơn vị:** Tỷ lệ thực trong `[0.0, 1.0]` (hoặc `%`).
- **Cách thu thập dữ liệu:** Tiêm các ca biến đổi byte/float32 từ bộ kịch bản `W08-A4`, đối chiếu nhật ký `FLServer.rejected_updates`, ngoại lệ `deserialize_weights()`, và log kiểm chứng `G5–G6` của `C3`.
- **Điều kiện PASS/FAIL:** `PENDING_MENTOR` *(chưa tự ấn định ngưỡng; kỳ vọng thiết kế hướng tới `1.0` cho giả mạo sau cam kết hash sau khi Mentor/A1 duyệt)*.
- **Trường hợp không đủ dữ liệu:** Nếu `total_tampered_updates == 0` -> trả `value = None`, `status = "NOT_APPLICABLE_NO_TAMPER_CASES"` (tránh chia cho 0 hoặc ngụy tạo `1.0`).
- **Nguồn dữ liệu & Module phụ trách:** `C2` (`src/fl/validation.py`, `src/fl/server.py`), `C3` (`src/federated/serialization.py`, `hash_contract.md`), `B3` (`G3` client gate), `W08-A4`.

### B. `SEC-M02` — False Rejection Rate (`FRR`)

- **Ý nghĩa:** Tỷ lệ các bản cập nhật **hoàn toàn hợp lệ** của Client trung thực bị từ chối nhầm bởi cơ chế kiểm tra hash, tuần tự hóa, hợp đồng metadata hoặc bộ lọc chống đầu độc Lớp 2 (`D-06`).
- **Mục tiêu đánh giá:** Bảo đảm cơ chế bảo mật và cầu nối đa nhóm (`C3 ↔ C2`, Non-IID Client drift) không cản trở quá trình hội tụ của Client hợp lệ.
- **Công thức:**
  $$\mathrm{FRR} = \frac{N_{\text{falsely\_rejected\_valid}}}{N_{\text{benign\_valid\_total}}}$$
- **Biến đầu vào:**
  - `total_benign_valid_updates` (`int >= 0`): Tổng số bản cập nhật hợp chuẩn hợp đồng gửi từ các Client trung thực (bao gồm kịch bản Non-IID).
  - `falsely_rejected_valid_updates` (`int`, `0 <= rejected <= total`): Số bản hợp lệ bị từ chối nhầm (ví dụ lỗi lệch thứ tự khóa `STATE_DICT_KEYS_MISMATCH` nếu thiếu cầu nối `reorder_state_dict_for_model()`, hoặc lọc nhầm Client Non-IID ở `Krum/Median`).
- **Đơn vị:** Tỷ lệ thực trong `[0.0, 1.0]` (hoặc `%`).
- **Cách thu thập dữ liệu:** Ghi log `accepted_updates` và `rejected_updates` theo `client_id`, `round_id` trên các phiên chạy sạch (`IID` và `Non-IID`) có bật đầy đủ lớp bảo mật `CFG-B`.
- **Điều kiện PASS/FAIL:** `PENDING_MENTOR` *(đặc biệt cần Mentor/A1 tách rõ ngưỡng cho kịch bản lỗi kỹ thuật cầu nối vs kịch bản Non-IID dưới bộ lọc Lớp 2)*.
- **Trường hợp không đủ dữ liệu:** Nếu `total_benign_valid_updates == 0` -> trả `value = None`, `status = "NOT_APPLICABLE_NO_VALID_UPDATES"`.
- **Nguồn dữ liệu & Module phụ trách:** `C2` (`src/fl/server.py`), `C3` (`src/fl/transport.py`), `src/integration/fl_e2e_bridge.py`, `B3` (`src/w05_b3/`).

### C. `SEC-M03` — Replay Rejection Rate (`RRR`)

- **Ý nghĩa:** Tỷ lệ các nỗ lực gửi lại bản cập nhật cũ hoặc giả mạo vòng huấn luyện (trùng `(task_id, round_id, client_id)`, tái sử dụng `nonce` / `update_id`, hoặc gửi gói trễ/vượt vòng `round_id != t`) bị hệ thống phát hiện và loại bỏ.
- **Mục tiêu đánh giá:** Kiểm chứng tính chống phát lại (*anti-replay*) và tính đơn điệu của vòng học FL giữa `UpdateValidator` (`C2`) và sổ cái `nonce` (`C3`).
- **Công thức:**
  $$\mathrm{RRR} = \frac{N_{\text{rejected\_replay}}}{N_{\text{replay\_attempts}}}$$
- **Biến đầu vào:**
  - `total_replay_attempts` (`int >= 0`): Tổng số ca thử nghiệm tấn công replay (gửi trùng trong vòng, gửi lại vòng cũ `t-1`, gửi vòng tương lai `t+1`, tái dùng `nonce`/`update_id`).
  - `rejected_replay_attempts` (`int`, `0 <= rejected <= total`): Số ca bị chặn đúng mã (`ERR_DUPLICATE_CLIENT_UPDATE`, `DUPLICATE_CLIENT_UPDATE`, `ERR_STALE_OR_WRONG_ROUND`, `ROUND_ID_MISMATCH`, `ERR_REPLAY_NONCE`).
- **Đơn vị:** Tỷ lệ thực trong `[0.0, 1.0]` (hoặc `%`).
- **Cách thu thập dữ liệu:** Chạy bộ kịch bản replay của `W08-A4` qua `FLServer.submit_update()` và Smart Contract/Nonce Registry của `C3`.
- **Điều kiện PASS/FAIL:** `PENDING_MENTOR`.
- **Trường hợp không đủ dữ liệu:** Nếu `total_replay_attempts == 0` -> trả `value = None`, `status = "NOT_APPLICABLE_NO_REPLAY_CASES"`.
- **Nguồn dữ liệu & Module phụ trách:** `C2` (`src/fl/validation.py` — lưu ý `PR #44 C1` siết kiểm tra kiểu `int` cho `round_id`), `C3` (`hash_contract.md Draft v0.2` §4.2.1 & §6).

### D. `SEC-M04` — Model Degradation dưới Tấn công Poisoning (`ΔMacro-F1` & `ΔFNR`)

- **Ý nghĩa:** Định lượng mức suy giảm năng lực phát hiện xâm nhập của Global Model khi bị Data Poisoning (như lật nhãn) hoặc Model Poisoning (Byzantine/sign-flip/scaling) so với mô hình đối chứng sạch chạy trên **cùng tập Kiểm thử khóa cứng** (`require_comparable = True`, `checkpoint_frozen = True`).
- **Mục tiêu đánh giá:** Đo lường mức độ tổn thương thực tế khi kẻ tấn công ký/băm hợp lệ bản cập nhật độc hại trước khi ghi hash (giới hạn §11.1 `hash_contract.md`) và hiệu quả của biện pháp phòng thủ Lớp 2 (`D-06` nếu được phê duyệt).
- **Công thức:**
  - Suy giảm `Macro-F1`:
    $$\Delta \mathrm{Macro\text{-}F1}_{\text{degrad}} = \mathrm{Macro\text{-}F1}_{\text{clean}} - \mathrm{Macro\text{-}F1}_{\text{poisoned}}$$
    *(Giá trị dương biểu thị suy giảm; đồng thời xuất trường `signed_macro_f1_shift = poisoned - clean` để khớp quy ước delta W04/W05).*
  - Biến động bỏ sót tấn công từng lớp $c \in \{\text{overall}, \text{dos}, \text{fuzzy}, \text{gear}, \text{rpm}\}$:
    $$\Delta \mathrm{FNR}_{\text{poison}}(c) = \mathrm{FNR}_{\text{poisoned}}(c) - \mathrm{FNR}_{\text{clean}}(c)$$
    *(Giá trị dương biểu thị tỷ lệ bỏ sót tấn công tăng lên dưới tấn công đầu độc).*
  - Tổng hợp đa hạt giống `[42, 43, 44]` báo cáo `Mean ± Std` với **`ddof = 1`**.
- **Biến đầu vào:** Cặp đầu ra dự đoán `.npz` (`y_true`, `y_pred`, `sample_ids`) của mô hình sạch (`CFG-A` hoặc `CFG-B clean`) và mô hình bị đầu độc (`CFG-B poisoned`) cùng `model_profile`, `task_mode`, `dataset_split` trùng khớp tuyệt đối.
- **Đơn vị:** Hiệu số tỷ lệ trong `[-1.0, 1.0]` (kèm điểm phần trăm `pp`).
- **Cách thu thập dữ liệu:** Chấm trực tiếp bằng `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` qua hàm `compute_model_degradation()` tại `src/w08_a3/security_metrics.py`.
- **Điều kiện PASS/FAIL:** `PENDING_MENTOR` *(phụ thuộc cấu hình tỷ lệ nút độc hại `f/K` từ `W08-A1` và quyết định `D-06`)*.
- **Trường hợp không đủ dữ liệu:** Nếu thiếu cặp chạy sạch hoặc poisoned, hoặc khác `sample_ids_sha256` / `model_profile`, từ chối so sánh hoặc trả `status = "PENDING_POISONING_RUNS"`; nếu lớp có `support == 0`, trả `None` (`NO_CLASS_SUPPORT`).
- **Nguồn dữ liệu & Module phụ trách:** `A3` (`src/w05_a3/phase2_evaluator.py`, `src/w08_a3/security_metrics.py`), `C2` (`src/fl/aggregation.py`), `W08-A1`, `W08-A4`.

### E. `SEC-M05` — Security & Verification Overhead (Độ trễ, Chi phí Kiểm chứng & Băng thông)

- **Ý nghĩa:** Đo chi phí thời gian và lưu lượng phát sinh thêm khi tích hợp cơ chế tuần tự hóa, băm SHA-256 và ghi/đối chiếu Blockchain (`CFG-B`) so với cấu hình FL thuần (`CFG-A`) theo đúng nguyên tắc tách 3 lớp độ trễ của `docs/fl_contract.md` §5.2.
- **Mục tiêu đánh giá:** Đánh giá tính khả thi vận hành thực tế của kiến trúc FL-Blockchain trên mạng CAN/môi trường phân tán (`REQ-10`).
- **Công thức:**
  - Tổng độ trễ vòng học tách lớp ở vòng $t$:
    $$T_{\text{round}}(t) = T_{\text{ids\_inf}}(t) + T_{\text{fl\_comm}}(t) + T_{\text{bc\_verify}}(t)$$
  - Chênh lệch độ trễ trung bình (`CFG-B` so với `CFG-A`):
    $$\Delta T_{\text{round}} = \overline{T}_{\text{round}}^{\text{CFG-B}} - \overline{T}_{\text{round}}^{\text{CFG-A}}, \qquad R_{\text{overhead}} = \frac{\Delta T_{\text{round}}}{\overline{T}_{\text{round}}^{\text{CFG-A}}}$$
  - Tỷ trọng thời gian kiểm chứng bảo mật trong một vòng:
    $$S_{\text{verify}}(t) = \frac{T_{\text{bc\_verify}}(t)}{T_{\text{round}}(t)}$$
  - Tổng hợp qua các vòng (`round_id >= 1`) gồm **`Mean`, `Std (ddof=1)`, `Median`, `p95`** cho: `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`, `bytes_tx`, `bytes_rx` (và thêm chi phí on-chain như `tx_gas_used` / `on_chain_confirm_ms` nếu `C3` dùng mạng Ethereum/Ganache mô phỏng thay vì mock ledger).
- **Biến đầu vào:** Nhật ký vòng học chuẩn hóa từng vòng có đủ `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`, `bytes_tx`, `bytes_rx` cho cả `CFG-A` (từ W07) và `CFG-B` (từ W08), kèm thông số phần cứng & Docker (`C4`).
- **Đơn vị:** `ms` (thời gian), tỷ lệ `ratio` / `%` (tỷ trọng overhead), `bytes` (băng thông truyền).
- **Cách thu thập dữ liệu:** Thu tự động từ log `FLServer` (`C2`), adapter `C3`, và script benchmark `C4`, sau đó tổng hợp qua `compute_overhead_summary()`.
- **Điều kiện PASS/FAIL:** `PENDING_MENTOR`.
- **Trường hợp không đủ dữ liệu:** Nếu chưa có log `CFG-B`, trả `status = "PENDING_CFG_B_TELEMETRY"`; nếu thiếu `CFG-A` đối chứng, chỉ xuất thống kê nội bộ `CFG-B` và giữ `delta_vs_cfg_a = None`.
- **Nguồn dữ liệu & Module phụ trách:** `docs/fl_contract.md` §5.2, `C2` (`FLServer`), `C3` (Blockchain/Hash ledger), `C4` (Docker compose benchmark), `A3` (`src/w08_a3/security_metrics.py`).

---

## 3. Security Test Matrix (GD3 — Đối chiếu Kiến trúc `fl_contract.md` & `hash_contract.md Draft v0.2`)

Ma trận dưới đây gồm **16 ca kiểm thử chuẩn hóa** lưu đồng bộ tại `results/w08_a3/security_test_matrix.{csv,json}`. Các kịch bản liên quan trực tiếp đến Threat Model (`W08-A1`) hoặc công cụ tấn công mới (`W08-A4`) được gắn trạng thái **`PENDING_*`** trung thực.

| Test ID | Security Scenario | Threat / Attack | Input / Điều kiện thử nghiệm | Expected Behavior | Metric liên quan | Evidence cần thu thập | Module phụ trách | Trạng thái (`17/12`) | Dependency | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|
| `SEC-TM-01` | Vòng hợp lệ `G3 → C3 → C2 → G5/G6` | Kiểm tra FRR nền | Gói `ClientUpdatePackage` hợp chuẩn, đúng `state_dict_keys`, SHA-256 hợp lệ, `nonce` duy nhất, `round_id == t` | Chấp nhận vào `S(t)`; `0` từ chối nhầm | `FRR`, `Overhead` | Log JSON `G4`, bản ghi ledger, hash khớp | `C2`, `C3`, Bridge `PR #42` | `READY_FOR_GD3_EXECUTION` | W08 Ledger / `CFG-B` runner | Cầu nối `reorder_state_dict_for_model()` đã xác thực ở W05 |
| `SEC-TM-02` | Sửa trọng số `G4` trên đường truyền | MITM / Sửa trọng số | Sửa ≥ 1 phần tử `float32` trong `updated_state_dict` không đổi `weights_sha256`/ledger | Từ chối `WEIGHTS_HASH_MISMATCH` / `ERR_HASH_MISMATCH` | `HMDR` | Log từ chối `client_id`, `expected` vs `actual` hash | `C2 validation.py`, `C3 G5-G6` | `PARTIAL_LOCAL_READY_PENDING_W08_A4` | `W08-A4`, `C3 G5-G6` | Kiểm tra cục bộ `C2` đã có; đối chiếu on-chain chờ `C3` GD3 |
| `SEC-TM-03` | Hỏng byte khung nhị phân `sgod-torch-bin-v1` | Hỏng gói tin / Can thiệp payload | Đảo bit byte bất kỳ sau `MAGIC_HEADER` `"SGOD"` | Ném `SerializationError` tại `deserialize_weights()` trước khi nạp | `HMDR` | Log ngoại lệ `SerializationError`, `0` cập nhật lọt server | `C3 serialization.py`, `transport.py` | `UNIT_VERIFIED_W04_AWAITING_GD3_HARNESS` | `W08-A4` harness | Checksum phủ `metadata_len + metadata + little-endian bytes` |
| `SEC-TM-04` | Sửa `metadata` (`num_samples` / `participant_id`) sau khi cam kết | Giả mạo metadata sau commit | Sửa trường JSON so với `metadata_hash` đã cam kết trên sổ cái | Từ chối lệch `metadata_hash` trước `FedAvg` | `HMDR` | Diff off-chain vs on-chain metadata | `C3 hash_contract.md`, `C2` | `PENDING_W08_C3_METADATA_HASH_IMPL` | `C3` cài `metadata_hash`, `W08-A4` | `hash_contract.md` §11.5: không tự phát hiện khai sai trước lúc hash |
| `SEC-TM-05` | Sửa trọng số Global tại cổng `G3` (`Server → Client`) | Tấn công chiều xuống (`G3`) | Sửa `global_state_dict` hoặc `global_model_hash` trong `GlobalWeightsPackage` | Client hủy nạp với `ERR_HASH_MISMATCH` | `HMDR` | Log từ chối ở `B3` Client | `B3`, `fl_contract.md` §3.2 | `PENDING_W08_B3_A4` | `W08-A1`, `W08-A4`, `B3 G3` gate | Cần kiểm tra thêm cổng G3 trong `B3` |
| `SEC-TM-06` | Gửi lặp cập nhật trong cùng vòng `t` | Intra-round Replay | Gửi 2 lần gói hợp lệ cùng `(task_id, round_id, client_id)` | Nhận lần 1; từ chối lần 2 `DUPLICATE_CLIENT_UPDATE` | `RRR`, `FRR` | `accepted == 1`, `rejected` có `DUPLICATE_CLIENT_UPDATE` | `C2 validation.py`, `server.py` | `IMPLEMENTED_C2_PENDING_GD3_E2E_RUN` | `W08-A4` script | Khóa trùng lặp trong `UpdateValidator.accepted_clients` |
| `SEC-TM-07` | Gửi lại gói vòng cũ `t-1` hoặc vòng tương lai `t+1` | Cross-round Replay | Gửi gói có `round_id != current_round_id` | Từ chối `ROUND_ID_MISMATCH` / `ERR_STALE_OR_WRONG_ROUND` | `RRR` | Trace `expected round_id` vs `received` | `C2 validation.py` | `IMPLEMENTED_C2_PENDING_GD3_E2E_RUN` | `W08-A4` script | `PR #44 (C1)` cũng đã khóa ép kiểu `bool`/`float` |
| `SEC-TM-08` | Tái sử dụng `nonce` / `update_id` qua các vòng hoặc tác vụ | Nonce Replay / Đụng độ ID | Dùng lại `nonce` hoặc `update_id` đã ghi sổ cái ở vòng trước | Sổ cái từ chối bản ghi trùng `nonce` / `update_id` | `RRR` | Log từ chối của Smart Contract / Nonce Registry | `C3` Smart Contract | `PENDING_W08_C3_A1_A4` | `C3` chốt phạm vi duy nhất `nonce`, `W08-A4` | Mở theo §15.3 `hash_contract.md` |
| `SEC-TM-09` | Đầu độc dữ liệu (`Label Flipping`) trên nút độc hại | Data Poisoning | Nút độc hại lật nhãn tấn công → `normal` trước train rồi tính SHA-256 trung thực | Hash vẫn `VALID` (§11.1); đo suy giảm `ΔMacro-F1`, `ΔFNR` hoặc kiểm chứng lớp 2 | `ΔMacro-F1`, `ΔFNR` (`DoS/Fuzzy/Gear/RPM`) | `.npz` sạch vs bị độc qua `Phase2Evaluator` | `A3`, `A1/C2 (D-06)`, `W08-A4` | `PENDING_W08_A1_A4_D06` | `W08-A1` (`f/K`), `W08-A4`, Mentor `D-06` | Chứng minh giới hạn §11.1 của chỉ dùng Hash |
| `SEC-TM-10` | Đầu độc mô hình (`Byzantine / Sign-flip / Scaling`) | Model Poisoning | Nút độc hại gửi `-alpha * delta` hữu hạn kèm SHA-256 hợp lệ | Đo `ΔMacro-F1`, `ΔFNR` dưới `FedAvg` so với phòng thủ Lớp 2 (`Krum`/`Median`) | `ΔMacro-F1`, `ΔFNR`, `FRR` | CSV/JSON đối chứng + log lọc Lớp 2 | `C2`, `A3`, `W08-A1`, `W08-A4` | `PENDING_W08_A1_A4_D06` | `W08-A1`, `W08-A4`, Mentor `D-06` | Cần kiểm tra thêm `FRR` đối với Non-IID thật khi bật lọc |
| `SEC-TM-11` | Tiêm tham số `NaN` / `±Inf` vào `state_dict` | Availability / Poisoning `NaN` | Đưa `NaN`/`+Inf` vào tensor bất kỳ | Chặn `NON_FINITE_TENSOR` / `ERR_NONFINITE_WEIGHTS`; giữ `W_t` nếu `|S(t)| == 0` | `ΔMacro-F1` (`0` suy giảm) | Log từ chối & trạng thái `round_failed` fallback | `C2 validation.py`, `aggregation.py`, `C3` | `IMPLEMENTED_C2_PENDING_GD3_E2E_RUN` | `W08-A4` negative suite | Bảo đảm `W_t <- W_{t-1}` không sập vòng học |
| `SEC-TM-12` | Sai `model_signature`, `model_version` hoặc `state_dict_keys` | Giả mạo kiến trúc / Model confusion | Gửi cập nhật khác phiên bản/kiến trúc (`18f` trộn `23f`, `MLP` trộn `1D-CNN`) | Chặn `MODEL_SIGNATURE_MISMATCH` / `STATE_DICT_KEYS_MISMATCH` | `FRR`, Validation | Log `FLServer.rejected_updates` | `C2 validation.py`, `A1 model_interface.md` | `IMPLEMENTED_C2_PENDING_GD3_E2E_RUN` | `W08-A4` negative suite | Bảo vệ quá trình chuyển đổi `MLP → 1D-CNN/LSTM` |
| `SEC-TM-13` | `num_samples` (`n_k`) sai kiểu (`bool`/`float`/`<=0`) hoặc thổi phồng | Weight-Dominance Spoofing | Gửi `n_k = True`, `0`, `-5` hoặc thổi phồng bất thường so với B1 | Lỗi kiểu/miền chặn bởi `ERR_INVALID_NUM_SAMPLES`; đối chiếu `expected_num_samples.json` | `FRR`, `ΔMacro-F1` | Log từ chối + đối khớp `B1 client_stats` | `C2 validation.py`, `B1`, `A1/A4` | `PARTIAL_LOCAL_READY_PENDING_W08_A1_A4` | `W08-A1` chính sách kiểm toán `n_k` | Kế thừa `results/client_stats/v1/expected_num_samples.json` (`B1 PR #30`) |
| `SEC-TM-14` | Lệch thứ tự khóa khi giải mã `C3 → C2` (vận hành sạch) | Rủi ro vận hành (`False Rejection`) | Giải mã `G4` theo thứ tự từ điển (không vs có `reorder_state_dict_for_model()`) | Không có cầu nối → `STATE_DICT_KEYS_MISMATCH`; có cầu nối → `FRR = 0.0` | `FRR` | Test `PR #39` & `PR #42` | `C3 transport.py`, Bridge `PR #42` | `VERIFIED_W05_BASELINE_MONITOR_GD3` | Duy trì bridge trong `CFG-B` | Đã chứng minh nguyên nhân trong `model_interface.md` §6.2 |
| `SEC-TM-15` | Chi phí độ trễ & băng thông khi bật Blockchain (`CFG-B` vs `CFG-A`) | Overhead / Bottleneck hệ thống | Chạy `K` Client qua `>= 3` vòng ở `CFG-A` (FL thuần) và `CFG-B` (FL + Blockchain) | Đo tách 3 lớp `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`, `bytes_tx/rx` | `Overhead` (`ms`, tỷ trọng, bytes) | Telemetry JSON/CSV `CFG-A` vs `CFG-B`, `seed`, phần cứng | `C2`, `C3`, `C4`, `A3` | `PENDING_CFG_B_AND_CFG_A_LOGS` | Log `W07 CFG-A` & benchmark `W08 CFG-B` | Bắt buộc tách 3 thành phần độ trễ theo `fl_contract.md` §5.2 |
| `SEC-TM-16` | Nhiễu biên / DLC ngoài miền (`DLC > 8`, CAN ID OOD, IAT spike) trước train/inference | Adversarial Input Perturbation | Đưa frame CAN lỗi/nhiễu qua `model()` trực tiếp vs `A4 guard` | `validate_raw_can_batch()` chặn đầu vào ngoài miền CAN trước `StandardScaler` | `FRR`, `ΔFNR` | Log guard `A4` + so sánh sạch/nhiễu | `A4 src/w05_a4/guards.py`, `C1/B2` | `PARTIAL_W05_A4_READY_PENDING_W08_A4` | `W08-A4` (`PR #45` đã merge `main`) | Theo `weakness_catalog_w06.json` (`W05-A4-W05`) |

---

## 4. Đối chiếu Trực tiếp với Tài liệu `A1` / `W08-A1`, `W08-A2` và `A4` / `W08-A4` (`18/12/2026`)

Kiểm tra trực tiếp `git fetch origin` lúc **`18/12/2026 22:26 (+07:00)`** cho thấy kho `SGOD-Group6-IDS` **đã có** nhánh `origin/feature/P3-W08-A2-weight-impact-probe` (`4523200`) của `W08-A2` và `PR #45` (`W05-A4`) đã merge vào `origin/main` (`399cb8c`), nhưng **chưa có** nhánh/tài liệu của `W08-A1`, `W08-A4` hay `W08-C3`. Do đó, `W08-A3` đối chiếu chặt với các tài liệu nền hiện có và đánh dấu rõ phần chờ xác nhận:

| Trục đối chiếu | Cơ sở đã có trong kho dự án (`A1`, `W08-A2`, `A4`, `C3`) | Phần còn thiếu (`PENDING_W08_A1` / `PENDING_W08_A4` / `PENDING_W08_C3`) | Cách xử lý trung thực trong `W08-A3` |
|---|---|---|---|
| **Tách Lớp 1 vs Lớp 2/3 & Bằng chứng `W08-A2` (`4523200`)** | `A1-W3-01 RV-02` tách *Integrity* (`SHA-256`) và *Benignness* (`Krum`/`Median`). `W08-A2` (`A2_W08_Weight_Impact_Verification.md`, `18` kịch bản trên `W05 MLP` & `W06 1D-CNN`, `15.002` mẫu Test HCRL `seed=42`) chứng minh: `single_bit_flip_lsb` chỉ bị Lớp 1 bắt (`relL2=0, Flip=0`), còn `fedavg_poisoned_client_1of3` vượt qua Lớp 1 nhưng làm sập `ΔMacro-F1` (`-0.9546` MLP / `-0.9792` 1D-CNN), và `classifier_head_poison` vượt global `Cosine` (`0.945`) nhưng bị bắt qua `max_layer_rel_l2=3.0` + Lớp 3 (`JS=0.6860`). | **`W08-A1` & Mentor (`D-06` & Ngưỡng):** `W08-A2` mới *đề xuất* ngưỡng ứng viên (`relL2>0.25`, `Cosine<0.85`, `max_layer_relL2>0.50`, `Flip>0.02`, `-ΔMacro-F1>0.02`, `JS>0.02`); chưa có `W08-A1` Threat Model (`f/K`) và chưa có phê duyệt chính thức của Mentor. | Đo tách `HMDR`/`RRR` (Lớp 1) với `ΔMacro-F1`/`ΔFNR`/`FRR` (tác động Poisoning & Lớp 2/3); giữ `D-06` và toàn bộ ngưỡng ở **`PENDING_MENTOR`**. |
| **Kiến trúc Blockchain & quy trình verify (`A1-W3-01` §5.2)** | `C3 hash_contract.md Draft v0.2` định nghĩa `weights_hash`, `metadata_hash`, `nonce`, `On-chain`/`Off-chain`. | **`W08-A1` (`D-03`, `D-04`, `OI-08`) & `W08-C3`:** Chưa chốt nền tảng Blockchain (`Ganache`/`Hardhat`) và luồng *Commit-before-Aggregate* vs *Verify-after-Commit*. | Ma trận tách `SEC-TM-04`, `08`, `15` ở trạng thái `PENDING_W08_C3_*`; bổ sung trường telemetry chuẩn `blockchain_verify_ms`. |
| **Biên đầu vào & độ nhạy `CAN ID` (`P2-W4-A4` & `P2-W5-A4 PR #45`)** | `A4` chứng minh `model.forward()` bỏ qua `DLC=9`/`DLC-mask mismatch` nếu thiếu `validate_raw_can_batch()`; `22f` vẫn lật `16.21%` khi tính lại temporal theo ID và `IAT 10x` lật `~20.6%`. | **`W08-A4`:** Chưa có kịch bản tiêm tấn công trọng số G3/G4, replay đa vòng và đầu độc nhãn/gradient GĐ3. | Ghi nhận `SEC-TM-16` kế thừa `src/w05_a4/guards.py` và gắn `PENDING_W08_A4` cho toàn bộ các ca tiêm tấn công GĐ3. |
| **Cầu nối tuần tự hóa & lỗi hợp đồng (`fl_contract.md` §7)** | Đã kiểm chứng `11` mã lỗi `ERR_*`, cầu nối `reorder_state_dict_for_model()`, và lỗi `round_id` `bool`/`float` (`PR #44 C1`). | **`W08-A1` (`n_k` audit) & `W08-A4` negative E2E:** Chưa có chính sách phát hiện thổi phồng `n_k` khi hợp đồng vẫn truyền `int > 0`. | Gắn `SEC-TM-13` đối chiếu với `results/client_stats/v1/expected_num_samples.json` của `B1` (`PR #30`). |

---

## 5. Danh sách Dependency còn thiếu cần phối hợp (`18/12/2026`)

| Bên liên quan | Hạng mục còn thiếu (`PENDING`) | Tác động tới `W08-A3` |
|---|---|---|
| **A1 (`W08-A1`) & Mentor** | 1. Threat Model chính thức GĐ3 (`f/K`, giả định kẻ tấn công nội bộ vs MITM).<br>2. Ngưỡng nghiệm thu PASS/FAIL chính thức cho `HMDR`, `FRR`, `RRR`, `ΔMacro-F1`, `ΔFNR`, `Overhead`.<br>3. Quyết định **`D-03`, `D-04`, `D-06`, `OI-08`** & chính sách kiểm toán `n_k`. | Khóa điều kiện PASS/FAIL và cấu hình thực nghiệm `SEC-TM-09`, `10`, `13`. |
| **A4 (`W08-A4`)** | Bộ kịch bản/script tạo mẫu tấn công sửa weights (`G3/G4`), replay, sửa metadata và Poisoning trên dữ liệu thật HCRL. | Cung cấp các sự kiện tấn công và dự đoán `.npz` bị độc để chạy tính số liệu thật. |
| **C3 (`W08-C3`)** | Triển khai thực tế `metadata_hash`, Smart Contract / sổ cái ghi-đọc `nonce`/`update_id`, và `G5–G6` verifier. | Đo thật `HMDR` (`SEC-TM-04`), `RRR` (`SEC-TM-08`) và `blockchain_verify_ms` (`SEC-TM-15`). |
| **C2 / B3 / C4 (`W07` → `W08`)** | Telemetry `CFG-A` (W07) và `CFG-B` (W08) tách đủ 3 lớp độ trễ + lưu lượng mạng. | Tính `Overhead` đối chứng `CFG-B` so với `CFG-A`. |

---

## 6. Kết quả Kiểm định & Checklist Definition of Done (DoD) — `W08-A3`

- **Phạm vi thực thi:** Kiểm thử đơn vị logic tính `HMDR`, `FRR`, `RRR`, `ΔMacro-F1`, `ΔFNR` (tổng hợp đa hạt giống `ddof = 1` + `overall_attack`), tách `3` lớp `Overhead` và kiểm định độ phủ `16/16` kịch bản trong Security Test Matrix; **không** giả lập kết quả thực nghiệm GĐ3.
- **Tệp xuất tại `results/w08_a3/`:** `security_metrics_spec.json`, `security_test_matrix.json`, `security_test_matrix.csv`, `security_eval_status.json`, và `SHA256SUMS.txt`.

| Tiêu chí DoD (`SGOD-P3-W08-A3`) | Trạng thái (`18/12/2026`) | Bằng chứng xác minh |
|---|---|---|
| Định nghĩa đủ 5 nhóm chỉ số bảo mật GĐ3 (ý nghĩa, mục tiêu, công thức, biến, đơn vị, thu thập, thiếu dữ liệu, module) | **ĐẠT** | Mục 2 tài liệu này + `results/w08_a3/security_metrics_spec.json` |
| Không tự đặt ngưỡng PASS/FAIL khi Mentor/nhóm chưa phê duyệt | **ĐẠT** | Toàn bộ ngưỡng gắn `PENDING_MENTOR` (`DEFAULT_THRESHOLD_POLICY`) |
| Xây dựng Security Test Matrix đủ 11 cột, đối chiếu `A1`/`A4`/`C2`/`C3` | **ĐẠT** | Mục 3–4 + `results/w08_a3/security_test_matrix.{csv,json}` (`16/16` kịch bản, `audit_matrix_contract_coverage = True`) |
| Triển khai code & unit test không phụ thuộc `A2 W06` | **ĐẠT** | `src/w08_a3/security_metrics.py`, `tests/w08_a3/test_w08_a3_security_metrics.py` |
| Đạt kiểm tra chất lượng trước PR (`pytest`, `ruff --target-version py310`, `pyrefly`, AST Python 3.10, UTF-8/LF, `0` private paths) | **ĐẠT** | Kiểm chứng trực tiếp trên nhánh `docs/P3-W08-A3-security-test-matrix` |
| Checksum toàn vẹn trong namespace W08 (`0` file root) | **ĐẠT** | `results/w08_a3/SHA256SUMS.txt` |
| Chuẩn bị PR riêng đúng quy ước `[P3-W8-A3] Security Metrics & Test Matrix` | **SẴN SÀNG** | Branch `docs/P3-W08-A3-security-test-matrix` sạch, chờ lệnh push mở PR |
