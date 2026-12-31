# BÁO CÁO KIỂM THỬ SỬA WEIGHTS, REPLAY GIẢ ĐỊNH & RANH GIỚI BẢO MẬT (`SGOD-P3-W09-A4`)

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Dự án** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ & REQ** | `SGOD-P3-W09-A4` (`REQ-09`) — Giai đoạn 3, Tuần 9 (`28/12/2026 – 31/12/2026`) |
| **Phụ trách** | **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, QA / Analysis & Testing) |
| **Reviewer đề xuất** | **C3 (Ánh)** — đối chiếu chéo với `blockchain/simulator.py` (`#76`) |
| **Phiên bản & Nhánh Git** | `v1.0` — `feature/P3-W09-A4-tamper-replay-tests` (tách từ `origin/main` `ad56598`) |
| **Hợp đồng đối chiếu** | `reports/a4/week08/A4_W08_Attack_Scenarios_Spec.md` (`#54`), `docs/W08-C2-VERIFY-HOOK-ERROR-MODEL.md` (`#66`), `src/w08_b1/hash_metadata.py` (`#58`, `contract_version="v2"`), đối chiếu kết quả chạy thật `W09-A2` |

---

## 1. Mục tiêu, Phạm vi & Tuyên bố Minh bạch Mock

Bộ kiểm thử tự động `SGOD-P3-W09-A4` hiện thực hóa và xác minh thực thi toàn bộ các kịch bản **sửa weights (`Weight Tampering`)**, **phát lại & giả mạo metadata (`Replay & Metadata Spoofing`)** và **phân tách ranh giới bảo mật (`Valid-Hash Poisoning`)** đã thiết kế trong `SGOD-P3-W08-A4` (`PR #54`) trên **2 checkpoint đóng băng thật** của Nhóm A:
- **`cnn1d_23f`** (`checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt`, `cnn1d_seq v2.0.0`, `state_dict_sha256 = dc8c2f22...`)
- **`mlp_23f`** (`checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt`, `mlp_baseline v1.0.0`, `state_dict_sha256 = 033a4e57...`)

> **Tuyên bố minh bạch (theo quy ước ClickUp W09):**
> - Trọng số đầu vào là **checkpoint đóng băng thật** (`verified checkpoint_sha256` & `state_dict_sha256`).
> - Sổ cái đối chiếu hash chạy trên **`src/w08_b1/hash_metadata.py::MockLedger`** với nhãn tường minh **`ledger_backend = "marked_local_mock_v2"` (`SIMULATED_HASH_LEDGER / MOCK_MARKED`)** tuân thủ 100% hợp đồng `v2`; không phải Blockchain/Fabric thật.
> - **Ranh giới khoa học:** Kết quả `VALID` từ Lớp 1 (Hash Ledger) **chỉ chứng minh gói cập nhật nguyên vẹn so với bản ghi trên sổ cái**, **KHÔNG** chứng minh trọng số lành tính — phòng thủ Model Poisoning thuộc kiểm thử riêng của Lớp 2/Lớp 3 (và W10).

---

## 2. Tổng hợp Kết quả 36 Kịch bản Kiểm thử (`18` kịch bản × `2` mô hình)

Nguồn dữ liệu: `results/w09_a4/w09_a4_tamper_replay_matrix.csv`, `w09_a4_tamper_replay_report.json` và `w09_a4_test_log.txt`.

### 2.1. Bảng KPI Bảo mật Lớp 1 (Hash + Validator)

| Chỉ số KPI | Kết quả đo (`36` kịch bản) | Mục tiêu / Kỳ vọng | Trạng thái |
|---|---:|---:|---|
| **Tổng số kịch bản đạt (`all_scenarios_passed`)** | **`36 / 36` (`100.00%`)** | `100%` | **PASS** |
| **Tỷ lệ phát hiện sửa weights (`HMDR / Tampering`)** | **`14 / 14` (`100.00%`)** | `100%` | **PASS** |
| **Tỷ lệ chặn Replay & Metadata giả mạo (`RRR`)** | **`16 / 16` (`100.00%`)** | `100%` | **PASS** |
| **Tỷ lệ từ chối nhầm gói sạch (`Benign FRR`)** | **`0 / 2` (`0.00%`)** | `0%` | **PASS** |
| **Tỷ lệ lọt Lớp 1 của `Valid-Hash Poisoning`** | **`4 / 4` (`100.00%` lọt L1)** | Khẳng định ranh giới L1 vs L2/L3 | **VERIFIED** |

### 2.2. Ma trận Chi tiết 18 Kịch bản (Áp dụng đồng nhất trên `cnn1d_23f` & `mlp_23f`)

| # | Nhóm | Mã kịch bản (`scenario_id`) | Tham chiếu W08-A4 | Mã trạng thái trả về | Tầng chặn / Xử lý | Kết quả |
|---:|---|---|---|---|---|---|
| 1 | Baseline | `intact_valid_update` | `CLEAN` | `VALID` | `NONE_ACCEPTED` | **PASS** |
| 2 | Weight Tampering | `tamper_bit_flip_lsb` | `ATK-T1` | `WEIGHTS_HASH_MISMATCH` | `L1A_BLOCKCHAIN_HASH` | **PASS** |
| 3 | Weight Tampering | `tamper_bit_flip_exponent` | `ATK-T2` | `WEIGHTS_HASH_MISMATCH` | `L1A_BLOCKCHAIN_HASH` | **PASS** |
| 4 | Weight Tampering | `tamper_corrupted_truncated_payload` | `ATK-T3` | `PAYLOAD_CORRUPTED` | `L1A_TRANSPORT` | **PASS** |
| 5 | Weight Tampering | `tamper_nan_weights` | `ATK-T3` | `NON_FINITE_TENSOR` | `L1B_VALIDATOR` | **PASS** |
| 6 | Weight Tampering | `tamper_inf_weights` | `ATK-T3` | `NON_FINITE_TENSOR` | `L1B_VALIDATOR` | **PASS** |
| 7 | Weight Tampering | `tamper_missing_state_dict_key` | `ATK-T3` | `STATE_DICT_SCHEMA_MISMATCH` | `L1B_VALIDATOR` | **PASS** |
| 8 | Weight Tampering | `tamper_wrong_dtype_float64` | `ATK-T3` | `DTYPE_MISMATCH` | `L1B_VALIDATOR` | **PASS** |
| 9 | Replay & Meta | `replay_duplicate_client_same_round` | `ATK-R2` | `DUPLICATE_CLIENT_UPDATE` | `L1B_VALIDATOR` | **PASS** |
| 10 | Replay & Meta | `replay_stale_round_id` | `ATK-R1` | `ROUND_MISMATCH` | `L1B_VALIDATOR` | **PASS** |
| 11 | Replay & Meta | `replay_duplicate_update_id_diff_content` | `ATK-R2` | `DUPLICATE_UPDATE` | `L1A_BLOCKCHAIN_HASH` | **PASS** |
| 12 | Replay & Meta | `replay_reused_nonce` | `ATK-R2` | `NONCE_REUSED` | `L1A_BLOCKCHAIN_HASH` | **PASS** |
| 13 | Replay & Meta | `metadata_tampered_num_samples` | `ATK-T3` | `METADATA_MISMATCH` | `L1A_BLOCKCHAIN_HASH` | **PASS** |
| 14 | Replay & Meta | `metadata_tampered_model_version` | `ATK-R3` | `MODEL_VERSION_MISMATCH` | `L1B_VALIDATOR` | **PASS** |
| 15 | Replay & Meta | `unrecorded_update_not_found` | `ATK-R3` | `NOT_FOUND` | `L1A_BLOCKCHAIN_HASH` | **PASS** |
| 16 | Replay & Meta | `unauthorized_participant` | `ATK-R3` | `UNAUTHORIZED_PARTICIPANT` | `L1B_VALIDATOR` | **PASS** |
| 17 | Boundary | `poisoned_valid_hash_sign_flip` | `ATK-P3` | `VALID` *(lọt L1)* | `L1_BYPASS_REQUIRES_L2_L3` | **PASS** |
| 18 | Boundary | `poisoned_valid_hash_classifier_head` | `ATK-P4` | `VALID` *(lọt L1)* | `L1_BYPASS_REQUIRES_L2_L3` | **PASS** |

---

## 3. Đối chiếu Thực nghiệm với `W09-A2` & Ghi chú Chuyển tiếp W10

- **Đối chiếu tác hại khi tắt verify (`W09-A2`):** Kịch bản `tamper_bit_flip_exponent` (`ATK-T2`) nếu không có Lớp 1A sẽ làm `1D-CNN 23f` tụt `Macro-F1` tới **`-0.1488`** (`0.9794 → 0.8306`, `Fuzzy FNR +86.98%`) và `MLP 23f` tụt **`-0.1471`**; khi bật Lớp 1A bị chặn `100%` bằng `WEIGHTS_HASH_MISMATCH`.
- **Đối chiếu giới hạn của Hash (`ATK-P3`, `ATK-P4`):** Cả 2 ca đầu độc có hash hợp lệ đều trả `VALID` ở Lớp 1 (trùng khớp 100% với `W09-A2` `layer1_hash_ledger`, nơi `Macro-F1` sụp xuống `0.000` nếu thiếu Lớp 2/3), xác nhận sự cần thiết của cổng cách ly `QUARANTINE_SUSPECTED_POISONING` ở Tuần 10.
- **Đề xuất kiểm tra chéo cho Reviewer `C3 (Ánh)`:** Đối chiếu 4 mã trạng thái sổ cái (`DUPLICATE_UPDATE`, `NONCE_REUSED`, `NOT_FOUND`, `UNAUTHORIZED_PARTICIPANT`) trong `w09_a4_tamper_replay_matrix.csv` với `blockchain/simulator.py` (`PR #76`) khi ghép lên `main`.

---

## 4. Hướng dẫn Tái lập & Vệ sinh Kho mã

```powershell
# Chạy từ thư mục gốc repo (không cần đặt tay PYTHONPATH)
python -B scripts/w09_a4/run_w09_a4_tamper_replay_suite.py
python -B -m pytest tests/w09_a4 -v
```

- **Kiểm định kỹ thuật:** `pytest tests/w09_a4 -v` đạt **100% PASS**; Python 3.10 AST hợp lệ; mã sạch `ruff --target-version py310`.
- **Vệ sinh tệp:** Cô lập tuyệt đối trong `scripts/w09_a4/`, `tests/w09_a4/`, `results/w09_a4/`, `reports/a4/week09/`; **UTF-8 không BOM**, xuống dòng **LF**, **0 đường dẫn máy cá nhân**, **0 dữ liệu HCRL thô**, `results/w09_a4/SHA256SUMS.txt` khớp 100%.
