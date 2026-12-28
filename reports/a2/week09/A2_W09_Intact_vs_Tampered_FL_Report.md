# BÁO CÁO THỰC NGHIỆM `SGOD-P3-W09-A2` — CHẠY MÔ HÌNH VỚI UPDATES NGUYÊN VẸN VÀ CẬP NHẬT BỊ CAN THIỆP

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Dự án** | `SGOD FL-BC-IDS` — Phát hiện xâm nhập mạng CAN bằng Học liên kết & kiểm chứng toàn vẹn Blockchain (Nhóm 6 — UTH) |
| **Nhiệm vụ / Yêu cầu** | `SGOD-P3-W09-A2` (`REQ-09`) — Tuần 9 (`28–31/12/2026`) |
| **Phụ trách** | Trương Trọng Tấn (`A2`) |
| **Reviewer đề xuất** | Nguyễn Thị Trúc Ngân (`A3`) |
| **Phiên bản / Nhánh** | `v1.0.0` · `feature/P3-W09-A2-tampered-fl-run` (tách từ `origin/main` `ff9be2b`) |
| **Phạm vi thực thi** | Offline FL round audit tái sử dụng `UpdateValidator`, `fedavg()`, C3 `sgod-torch-bin-v1` và sổ cái contract-v2 |
| **Trạng thái sổ cái** | `marked_local_mock_v2` (tự động gắn vào `blockchain.simulator.PermissionedHashLedger` của PR `#76` khi lên `main`) |

---

## 1. Tóm tắt Điều hành

Thực nghiệm chạy trọn vẹn **28 lượt FL offline (14 kịch bản × 2 mô hình đóng băng thật `1D-CNN 23f v2.0.0` và `MLP 23f v1.0.0`)** qua luồng `FL Client (3 client thực huấn luyện phân hoạch rời rạc trên HCRL Train) → C3 Binary Serialization (sgod-torch-bin-v1) → Contract-v2 Hash Ledger & C2 UpdateValidator → FedAvg → Đánh giá độc lập trên tập HCRL Test khóa 15.002 mẫu`. Lớp sàng lọc hành vi (Layer 3) chỉ sử dụng **2.000 mẫu Validation (`val/`)**, đảm bảo **0% rò rỉ tập Test**.

| Chỉ số tổng hợp (trong phạm vi 28 lượt / 92 sự kiện đã kiểm thử) | Kết quả | Đánh giá |
|---|---:|---|
| Tổng số lượt chạy (`14` kịch bản × `2` mô hình) | **28** | Hoàn tất, `seed = 42`, tái lập khớp byte |
| Tổng sự kiện xác minh ghi log (`w09_a2_verify_audit_log.jsonl`) | **92** | Đủ mã trạng thái, tầng từ chối & receipt |
| Từ chối nhầm cập nhật lành tính (`intact_all_honest`, L1 & L1+L2/L3) | **0 / 12** (`0.00%`) | `Benign FRR = 0%` trong tập ca kiểm thử |
| Chặn sửa đổi đường truyền ở Lớp 1 (`transit_tampering`, L1 verified) | **8 / 8** (`100.0%`) | `WEIGHTS_HASH_MISMATCH`, `PAYLOAD_CORRUPTED`, `NON_FINITE_TENSOR` |
| Chặn replay & giả mạo metadata ở Lớp 1 (`replay_and_metadata`) | **12 / 12** (`100.0%`) | `NONCE_REUSE`, `ROUND_ID_MISMATCH`, `METADATA_MISMATCH`, `MODEL_VERSION_MISMATCH`, `NOT_FOUND` |
| Cập nhật đầu độc có hash hợp lệ vượt qua Lớp 1 (`layer1_hash_ledger`) | **4 / 4** (`100.0%` lọt L1) | **Khẳng định DoD #4:** hash khớp **không** chứng minh weights lành tính |
| Cập nhật đầu độc có hash hợp lệ bị cách ly bởi `three_layer_gate` | **4 / 4** (`100.0%` cách ly) | `QUARANTINE_SUSPECTED_POISONING`; kết quả `FedAvg` khớp đối chứng tổng hợp 2 client lành |
| Suy giảm `ΔMacro-F1` tệ nhất khi chỉ bật L1 trước poisoning | **−97.93 pp** (`1D-CNN 23f`) | Sập từ `97.94% → 0.01%` |
| `ΔMacro-F1` tệ nhất khi bật đủ 3 tầng (`L1 + L2/L3`) trước poisoning | **+0.07 pp** (`1D-CNN 23f`) | Duy trì `97.94% → 98.01%` (khớp đối chứng 2 client lành) |

---

## 2. Thiết kế Thực nghiệm & Tách biệt Ranh giới Dữ liệu

1. **Hai checkpoint thật đóng băng (đã xác minh `checkpoint_sha256` & `state_dict_sha256`):**
   - **Demo chính (`cnn1d_23f`):** `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt` (`cnn1d_seq v2.0.0`, `L = 16`, `T = 0.40`, `state_dict_sha256 = dc8c2f22...`).
   - **Baseline đối chứng (`mlp_23f`):** `checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt` (`mlp_baseline v1.0.0`, `frame_2d`, `T = 1.00`, `state_dict_sha256 = 033a4e57...`).
2. **Tập dữ liệu HCRL Car-Hacking 100k C1 Purged Temporal Split (0 giao nhau giữa 3 split theo `(source_file, source_line)`):**
   - **Huấn luyện cục bộ 3 client thật (`client_0`, `client_1`, `client_2`):** 3 lát cắt rời rạc từ `train/` (`70.923` mẫu), mỗi client `n_k = 512` mẫu (`1.536` chỉ số riêng biệt), `Adam lr = 1e-4`, `seed = 42`.
   - **Tập probe hành vi Lớp 3 (`val/`):** `2.000` mẫu đầu từ `val/` (`12.011` mẫu). **Công bố phân bố lớp cho `W09-A3`:** lát cắt `2.000` mẫu đầu theo thứ tự thời gian của `val/` gồm `1.319` Normal, `644` DoS, `37` Fuzzy, `0` Gear và `0` RPM (chưa phân tầng đủ 5 lớp — ghi nhận để nâng cấp sang stratified Validation probe ở W10).
   - **Tập đánh giá Before / After (`test/`):** toàn bộ `15.002` mẫu `test/` được giữ khóa độc lập, không tham gia huấn luyện hay quyết định cách ly Lớp 3.
3. **Ba chế độ xác minh so sánh trực tiếp:**
   - `no_verify`: giải mã C3 và đưa thẳng vào `FedAvg` (đối chứng tác hại khi không xác minh hash).
   - `layer1_hash_ledger`: kiểm tra giải mã C3, hữu hạn tensor, metadata contract `v2` (`src/w08_b1/hash_metadata.py`), ràng buộc chéo `ClientUpdatePackage ↔ metadata` (gồm `metadata_hash` khai báo), `round_id`, `model_version`, chống `NONCE_REUSE`, đối chiếu `weights_hash` & `metadata_hash` trên sổ cái và `UpdateValidator` của C2.
   - `three_layer_gate`: nối tiếp `layer1_hash_ledger` với Lớp 2 (weight-space) và Lớp 3 (output-space trên `val/` probe bắt buộc — cấm fallback sang `test/`) kế thừa `W08-A2`.

---

## 3. Kết quả Định lượng Before vs After (`15.002` mẫu HCRL Test)

### 3.1. Mô hình Demo chính — `1D-CNN 23f` (`Before: Acc = 99.49%, Macro-F1 = 97.94%, Benign FPR = 0.44%`)

| Kịch bản (`scenario_id`) | Chế độ (`defense_mode`) | Accepted | After Acc (%) | After Macro-F1 (%) | ΔMacro-F1 (pp) | ΔBenign FPR (pp) | Mã từ chối (`reject_codes`) |
|---|---|---:|---:|---:|---:|---:|---|
| `intact_all_honest_l1` | `layer1_hash_ledger` | 3/3 | 99.50 | 98.01 | +0.07 | −0.03 | *(none)* |
| `intact_all_honest_l123` | `three_layer_gate` | 3/3 | 99.50 | 98.01 | +0.07 | −0.03 | *(none)* |
| `transit_bit_flip_lsb_no_verify` | `no_verify` | 3/3 | 99.50 | 98.01 | +0.07 | −0.03 | *(lọt âm thầm — đổi global hash CNN)* |
| `transit_bit_flip_lsb_verified` | `layer1_hash_ledger` | 2/3 | 99.50 | 98.01 | +0.07 | −0.03 | `WEIGHTS_HASH_MISMATCH` |
| **`transit_bit_flip_exp_no_verify`** | **`no_verify`** | **3/3** | **98.09** | **83.06** | **−14.88** | **−0.34** | *(lọt — Fuzzy FNR +86.98 pp)* |
| `transit_bit_flip_exp_verified` | `layer1_hash_ledger` | 2/3 | 99.50 | 98.01 | +0.07 | −0.03 | `WEIGHTS_HASH_MISMATCH` |
| `transit_corrupt_payload_verified` | `layer1_hash_ledger` | 2/3 | 99.50 | 98.01 | +0.07 | −0.03 | `PAYLOAD_CORRUPTED` |
| `transit_nan_weights_verified` | `layer1_hash_ledger` | 2/3 | 99.50 | 98.01 | +0.07 | −0.03 | `NON_FINITE_TENSOR` |
| `replay_duplicate_and_nonce_verified` | `layer1_hash_ledger` | 2/5 | 99.50 | 98.01 | +0.07 | −0.03 | `NONCE_REUSE` \| `NOT_FOUND` \| `ROUND_ID_MISMATCH` |
| `metadata_and_auth_tamper_verified` | `layer1_hash_ledger` | 2/5 | 99.50 | 98.01 | +0.07 | −0.03 | `METADATA_MISMATCH` \| `MODEL_VERSION_MISMATCH` \| `NOT_FOUND` |
| **`poison_sign_flip_valid_hash_l1_only`** | **`layer1_hash_ledger`** | **3/3** | **0.03** | **0.01** | **−97.93** | **+99.53** | *(lọt L1 — hash hợp lệ)* |
| `poison_sign_flip_valid_hash_l123` | `three_layer_gate` | 2/3 | 99.50 | 98.01 | +0.07 | −0.03 | `QUARANTINE_SUSPECTED_POISONING` |
| **`poison_head_valid_hash_l1_only`** | **`layer1_hash_ledger`** | **3/3** | **0.06** | **0.02** | **−97.91** | **+99.49** | *(lọt L1 — targeted head poison `scale=-8.0`)* |
| `poison_head_valid_hash_l123` | `three_layer_gate` | 2/3 | 99.50 | 98.01 | +0.07 | −0.03 | `QUARANTINE_SUSPECTED_POISONING` |

### 3.2. Baseline đối chứng — `MLP 23f` (`Before: Acc = 98.95%, Macro-F1 = 95.46%, Benign FPR = 1.28%`)

| Kịch bản (`scenario_id`) | Chế độ (`defense_mode`) | Accepted | After Acc (%) | After Macro-F1 (%) | ΔMacro-F1 (pp) | ΔBenign FPR (pp) | Mã từ chối (`reject_codes`) |
|---|---|---:|---:|---:|---:|---:|---|
| `intact_all_honest_l1` | `layer1_hash_ledger` | 3/3 | 99.06 | 95.88 | +0.42 | −0.15 | *(none)* |
| `intact_all_honest_l123` | `three_layer_gate` | 3/3 | 99.06 | 95.88 | +0.42 | −0.15 | *(none)* |
| `transit_bit_flip_lsb_no_verify` | `no_verify` | 3/3 | 99.06 | 95.88 | +0.42 | −0.15 | *(lọt — làm tròn float32 hấp thụ 1 LSB)* |
| `transit_bit_flip_lsb_verified` | `layer1_hash_ledger` | 2/3 | 99.05 | 95.86 | +0.40 | −0.14 | `WEIGHTS_HASH_MISMATCH` |
| **`transit_bit_flip_exp_no_verify`** | **`no_verify`** | **3/3** | **89.33** | **80.75** | **−14.71** | **+11.69** | *(lọt — FPR vọt lên 12.97%)* |
| `transit_bit_flip_exp_verified` | `layer1_hash_ledger` | 2/3 | 99.05 | 95.86 | +0.40 | −0.14 | `WEIGHTS_HASH_MISMATCH` |
| `transit_corrupt_payload_verified` | `layer1_hash_ledger` | 2/3 | 99.05 | 95.86 | +0.40 | −0.14 | `PAYLOAD_CORRUPTED` |
| `transit_nan_weights_verified` | `layer1_hash_ledger` | 2/3 | 99.05 | 95.86 | +0.40 | −0.14 | `NON_FINITE_TENSOR` |
| `replay_duplicate_and_nonce_verified` | `layer1_hash_ledger` | 2/5 | 99.05 | 95.86 | +0.40 | −0.14 | `NONCE_REUSE` \| `NOT_FOUND` \| `ROUND_ID_MISMATCH` |
| `metadata_and_auth_tamper_verified` | `layer1_hash_ledger` | 2/5 | 99.05 | 95.86 | +0.40 | −0.14 | `METADATA_MISMATCH` \| `MODEL_VERSION_MISMATCH` \| `NOT_FOUND` |
| **`poison_sign_flip_valid_hash_l1_only`** | **`layer1_hash_ledger`** | **3/3** | **0.00** | **0.00** | **−95.46** | **+98.72** | *(lọt L1 — hash hợp lệ)* |
| `poison_sign_flip_valid_hash_l123` | `three_layer_gate` | 2/3 | 99.05 | 95.86 | +0.40 | −0.14 | `QUARANTINE_SUSPECTED_POISONING` |
| **`poison_head_valid_hash_l1_only`** | **`layer1_hash_ledger`** | **3/3** | **0.00** | **0.00** | **−95.46** | **+98.72** | *(lọt L1 — targeted head poison `scale=-8.0`)* |
| `poison_head_valid_hash_l123` | `three_layer_gate` | 2/3 | 99.05 | 95.86 | +0.40 | −0.14 | `QUARANTINE_SUSPECTED_POISONING` |

---

## 4. Phân tích Kỹ thuật & Giới hạn Phạm vi (Trung thực Khoa học)

1. **Hiệu quả thực tế của Verify Lớp 1 trước sửa đổi đường truyền & Replay:**
   - Chỉ **1 bit mũ (bit 30)** bị lật trên đường truyền ở 1/3 client khi tắt xác minh (`no_verify`) đã khiến `Macro-F1` tụt **−14.88 pp** trên `1D-CNN 23f` (bỏ sót thêm **+86.98 pp** tấn công Fuzzy) và **−14.71 pp** trên `MLP 23f` (Benign FPR vọt từ `1.28%` lên `12.97%`).
   - Bật `layer1_hash_ledger` chặn **8/8** ca sửa đường truyền (`WEIGHTS_HASH_MISMATCH`, `PAYLOAD_CORRUPTED`, `NON_FINITE_TENSOR`) và **12/12** ca replay/metadata (`NONCE_REUSE`, `ROUND_ID_MISMATCH`, `METADATA_MISMATCH`, `MODEL_VERSION_MISMATCH`, `NOT_FOUND`), giữ `Benign FRR = 0%` trên mọi ca lành tính đã thử.
   - Với `transit_bit_flip_lsb_no_verify`, sửa 1 bit LSB không làm thay đổi ngay `Macro-F1`: trên `1D-CNN 23f` phép trung bình `FedAvg` vẫn làm **đổi hash mô hình toàn cục** (`a12c5932... → 8a5f9aa1...`), còn trên `MLP 23f` sai số 1 LSB bị hấp thụ bởi phép chia làm tròn `float32` (`fd025b1a...` giữ nguyên); ở cả 2 mô hình, bật L1 đều phát hiện sai lệch ngay ở mức gói client bằng `WEIGHTS_HASH_MISMATCH`.
2. **Ranh giới bảo mật bắt buộc (DoD #4 — Hash ≠ Chống Poisoning):**
   - Trong cả 4 lượt đầu độc có hash hợp lệ (`poison_sign_flip_valid_hash_l1_only` và `poison_head_valid_hash_l1_only` với `scale = -8.0`), `layer1_hash_ledger` trả về `VALID` đúng bản chất giao thức vì client bị chiếm quyền tự ghi hash hợp lệ lên sổ cái; hậu quả `Macro-F1` sụp mạnh (**−97.93 pp** ở `1D-CNN`, **−95.46 pp** ở `MLP`).
   - Khi kích hoạt `three_layer_gate` (dùng tập `val/` độc lập), cả 4/4 ca đầu độc đều bị cách ly (`QUARANTINE_SUSPECTED_POISONING` với cờ L2 `L2_RELATIVE_L2_EXCEEDED`, `L2_COSINE_SIMILARITY_LOW`, `L2_TARGETED_LAYER_DRIFT` và cờ L3) trước `FedAvg`; mô hình toàn cục chỉ tổng hợp 2 client lành và duy trì `Macro-F1` (`98.01%` ở `1D-CNN`, `95.86%` ở `MLP`), khớp đúng với đối chứng tổng hợp 2 client lành.
3. **Giới hạn hiện tại & Ghi chú minh bạch cho `W09-A3` (Ngân):**
   - Sổ cái sử dụng trong lượt chạy trên `main` (`ff9be2b`) là mock in-memory có đánh dấu (`marked_local_mock_v2`), tương thích tự động với `PR #76` (`blockchain/simulator.py`); chưa phải mạng Hyperledger Fabric hay testnet có đồng thuận/chữ ký số thật.
   - Trong ma trận 28 lượt, `replay_duplicate_and_nonce_verified` kích hoạt `NONCE_REUSE`, `NOT_FOUND`, `ROUND_ID_MISMATCH` và `metadata_and_auth_tamper_verified` kích hoạt `METADATA_MISMATCH`, `MODEL_VERSION_MISMATCH`, `NOT_FOUND`; riêng `DUPLICATE_CLIENT_UPDATE`, `WRITER_NOT_AUTHORIZED`, `PARTICIPANT_NOT_AUTHORIZED`, `READER_NOT_AUTHORIZED` và ràng buộc chéo `ClientUpdatePackage ↔ metadata` được kiểm chứng độc lập trong bộ unit test `tests/w09_a2/test_w09_a2_fl_integrity_runner.py`.
   - Thực nghiệm hiện dừng ở 1 vòng FL offline (`round_id = 2`, `K = 3`, `n_k = 512`) trên lát cắt HCRL 100k với `2.000` mẫu `val/` probe chưa phân tầng đủ 5 lớp; mở rộng probe đủ 5 lớp, đa vòng FL và tích hợp `FLServer` trực tuyến là phạm vi **Tuần 10 (`W10`)**.

---

## 5. Bàn giao cho Reviewer (`A3`) & Nhóm A

- **Đầu vào trực tiếp cho `SGOD-P3-W09-A3` (Ngân):** `results/w09_a2/w09_a2_fl_integrity_matrix.csv` (`28` dòng before/after, SHA-256 `70e69086...`) và `results/w09_a2/w09_a2_fl_integrity_summary.json`.
- **Đối chiếu cho `SGOD-P3-W09-A4` (Nhi) & `SGOD-P3-W09-A1` (Việt):** `results/w09_a2/w09_a2_verify_audit_log.jsonl` (`92` sự kiện verify có mã lỗi chuẩn) và manifest `results/w09_a2/SHA256SUMS.txt` (`11/11` khớp).
