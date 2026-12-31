# PHÂN TÍCH ĐỊNH LƯỢNG BEFORE–AFTER METRICS (`SGOD-P3-W09-A3` / `REQ-09`)

- **Nhiệm vụ / Yêu cầu:** `SGOD-P3-W09-A3` (`REQ-09`)
- **Owner:** `A3 (Nguyen Thi Truc Ngan)` · **Reviewer đề xuất:** `A2 (Truong Trong Tan)`
- **Nguồn dữ liệu đầu vào:** `SGOD-P3-W09-A2` trên nhánh `feature/P3-W09-A2-tampered-fl-run` (`HCRL Car-Hacking 100k C1 purged temporal split (train=70,923 samples -> 3 disjoint clients x 512 samples/client; test=15,002 samples locked evaluation)`, `seed=42`, sổ cái `marked_local_mock_v2`)
- **Loại dữ liệu:** `observed_from_w09_a2_frozen_checkpoints` (`28` lượt chạy trên checkpoint đóng băng `mlp_23f` & `cnn1d_23f`, `92` sự kiện verify)
- **Chính sách ngưỡng:** `PENDING_MENTOR` *(Không tự chốt ngưỡng nghiệm thu thay Mentor)*

---

## 1. Phương pháp tách hai trục Before–After (Đảm bảo So sánh Công bằng)

Để tránh nhầm lẫn giữa biến động tự nhiên sau 1 vòng FedAvg với tác động thực sự của cơ chế bảo mật, W09-A3 tách biệt hai trục đo lường:

1. **Trục 1 — Within-Round (`Before Round W_{t-1}` vs `After Round W_t`):** Đo dịch chuyển Accuracy, Macro-F1, Benign FPR và FNR từng lớp trên cùng phạm vi dữ liệu đánh giá khóa (`HCRL Car-Hacking 100k C1 purged temporal split (train=70,923 samples -> 3 disjoint clients x 512 samples/client; test=15,002 samples locked evaluation)`) sau 1 vòng tổng hợp.
2. **Trục 2 — Counterfactual Defense Intervention (`Before Defense` vs `After Defense`):** Khóa cứng `model_label`, `model_version`, `baseline_global_hash`, `seed=42`, `dataset_scope` rồi đối chứng trực tiếp `no_verify` vs `layer1_hash_ledger` (với sửa đường truyền) và `layer1_hash_ledger` vs `three_layer_gate` (với đầu độc có hash hợp lệ).

> **Quy tắc chia cho 0 & thiếu dữ liệu:** Các giá trị nền `before == 0.0` (như `mlp_23f` (DOS/FUZZY/GEAR/RPM), `cnn1d_23f` (DOS/FUZZY); trong khi các lớp còn lại có baseline khác 0 như `cnn1d_23f` (GEAR=1.12%, RPM=1.37%)) chỉ báo cáo chênh lệch tuyệt đối (điểm phần trăm, pp), không tính `%` tương đối (`N/A_ZERO_BASELINE`). Độ trễ & băng thông `CFG-B vs CFG-A` hiện giữ **`PENDING_CFG_B_ONLINE_TELEMETRY`**.

---

## 2. Kết quả Tổng hợp Cổng Kiểm chứng Bảo mật (Từ `92` sự kiện Audit Log)

| Phạm vi | HMDR Before (`no_verify`) | HMDR After (`L1 Gate`) | Benign FRR (Active Gates) | Replay & Metadata RRR | Poison L1-Only Blocked | Poison L1+L2+L3 Quarantined |
|---|---:|---:|---:|---:|---:|---:|
| `mlp_23f` | 0/2 (0.0%) | 4/4 (100.0%) | 0/26 (0.0%) | 6/6 (100.0%) | 0/2 (0.0%) | 2/2 (100.0%) |
| `cnn1d_23f` | 0/2 (0.0%) | 4/4 (100.0%) | 0/26 (0.0%) | 6/6 (100.0%) | 0/2 (0.0%) | 2/2 (100.0%) |
| `all_models` | 0/4 (0.0%) | 8/8 (100.0%) | 0/52 (0.0%) | 12/12 (100.0%) | 0/4 (0.0%) | 4/4 (100.0%) |

- **Độ trễ & Băng thông (`SEC-M05`, `CFG-B vs CFG-A`):** `PENDING_CFG_B_ONLINE_TELEMETRY` *(chưa có số liệu đo thời gian 3 lớp trực tuyến từ `C2/C3/C4`)*. 

---

## 3. Bảng Đối chứng Counterfactual (`Before Defense` vs `After Defense`)

| Mã cặp | Mô hình | Tác nhân / Kịch bản | Trước bảo vệ (`After Macro-F1`) | Sau bảo vệ (`After Macro-F1`) | Mức cứu vãn `ΔMacro-F1` | `ΔBenign FPR` (After−Before) | Mã từ chối / cách ly |
|---|---|---|---|---:|---:|---:|---|
| `CF-INTACT-RETENTION` | `mlp_23f` | All honest updates (3 clients) | 95.88% | 95.88% | +0.00 pp | +0.00 pp | `NONE` |
| `CF-TRANSIT-LSB` | `mlp_23f` | 1-bit LSB weight flip in transit | 95.88% | 95.86% | -0.02 pp | +0.01 pp | `WEIGHTS_HASH_MISMATCH` |
| `CF-TRANSIT-EXP` | `mlp_23f` | 1-bit exponent weight flip (bit 30) in transit | 80.75% | 95.86% | +15.12 pp | -11.82 pp | `WEIGHTS_HASH_MISMATCH` |
| `CF-POISON-SIGNFLIP` | `mlp_23f` | Sign-flip model poisoning with valid on-chain hash | 0.00% | 95.86% | +95.86 pp | -98.86 pp | `QUARANTINE_SUSPECTED_POISONING` |
| `CF-POISON-HEAD` | `mlp_23f` | Targeted classifier-head poisoning (scale=-8.0) with valid hash | 0.00% | 95.86% | +95.86 pp | -98.86 pp | `QUARANTINE_SUSPECTED_POISONING` |
| `CF-INTACT-RETENTION` | `cnn1d_23f` | All honest updates (3 clients) | 98.01% | 98.01% | +0.00 pp | +0.00 pp | `NONE` |
| `CF-TRANSIT-LSB` | `cnn1d_23f` | 1-bit LSB weight flip in transit | 98.01% | 98.01% | +0.00 pp | +0.00 pp | `WEIGHTS_HASH_MISMATCH` |
| `CF-TRANSIT-EXP` | `cnn1d_23f` | 1-bit exponent weight flip (bit 30) in transit | 83.06% | 98.01% | +14.95 pp | +0.31 pp | `WEIGHTS_HASH_MISMATCH` |
| `CF-POISON-SIGNFLIP` | `cnn1d_23f` | Sign-flip model poisoning with valid on-chain hash | 0.01% | 98.01% | +98.00 pp | -99.56 pp | `QUARANTINE_SUSPECTED_POISONING` |
| `CF-POISON-HEAD` | `cnn1d_23f` | Targeted classifier-head poisoning (scale=-8.0) with valid hash | 0.02% | 98.01% | +97.98 pp | -99.52 pp | `QUARANTINE_SUSPECTED_POISONING` |

![Before vs After Macro-F1](../../../results/w09_a3/figures/fig1_w09_a3_before_after_macro_f1_by_scenario.png)

![Counterfactual Defense Rescue](../../../results/w09_a3/figures/fig2_w09_a3_defense_counterfactual_rescue.png)

![Security Gate Rates and Per-Class FNR](../../../results/w09_a3/figures/fig3_w09_a3_security_gate_rates_and_per_class_fnr.png)

---

## 4. Bảng chi tiết Trục 1 (`Before Round` vs `After Round`, `28` lượt)

| Mô hình | Kịch bản (`scenario_id`) | Chế độ | Accept/Total | Before Acc | After Acc | Before F1 | After F1 | `ΔMacro-F1` | `ΔFNR Fuzzy` | `ΔFNR DoS` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_23f` | `intact_all_honest_l1` | `layer1_hash_ledger` | 3/3 | 98.95% | 99.06% | 95.46% | 95.88% | +0.42 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `intact_all_honest_l123` | `three_layer_gate` | 3/3 | 98.95% | 99.06% | 95.46% | 95.88% | +0.42 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `transit_bit_flip_lsb_no_verify` | `no_verify` | 3/3 | 98.95% | 99.06% | 95.46% | 95.88% | +0.42 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `transit_bit_flip_lsb_verified` | `layer1_hash_ledger` | 2/3 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `transit_bit_flip_exp_no_verify` | `no_verify` | 3/3 | 98.95% | 89.33% | 95.46% | 80.75% | -14.71 pp | +0.00 pp | +0.00 pp |
| `mlp_23f` | `transit_bit_flip_exp_verified` | `layer1_hash_ledger` | 2/3 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `transit_corrupt_payload_verified` | `layer1_hash_ledger` | 2/3 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `transit_nan_weights_verified` | `layer1_hash_ledger` | 2/3 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `replay_duplicate_and_nonce_verified` | `layer1_hash_ledger` | 2/5 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `metadata_and_auth_tamper_verified` | `layer1_hash_ledger` | 2/5 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `poison_sign_flip_valid_hash_l1_only` | `layer1_hash_ledger` | 3/3 | 98.95% | 0.00% | 95.46% | 0.00% | -95.46 pp | +100.00 pp | +100.00 pp |
| `mlp_23f` | `poison_sign_flip_valid_hash_l123` | `three_layer_gate` | 2/3 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `mlp_23f` | `poison_head_valid_hash_l1_only` | `layer1_hash_ledger` | 3/3 | 98.95% | 0.00% | 95.46% | 0.00% | -95.46 pp | +100.00 pp | +100.00 pp |
| `mlp_23f` | `poison_head_valid_hash_l123` | `three_layer_gate` | 2/3 | 98.95% | 99.05% | 95.46% | 95.86% | +0.40 pp | +0.52 pp | +0.00 pp |
| `cnn1d_23f` | `intact_all_honest_l1` | `layer1_hash_ledger` | 3/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `intact_all_honest_l123` | `three_layer_gate` | 3/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `transit_bit_flip_lsb_no_verify` | `no_verify` | 3/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `transit_bit_flip_lsb_verified` | `layer1_hash_ledger` | 2/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `transit_bit_flip_exp_no_verify` | `no_verify` | 3/3 | 99.49% | 98.09% | 97.94% | 83.06% | -14.88 pp | +86.98 pp | +0.83 pp |
| `cnn1d_23f` | `transit_bit_flip_exp_verified` | `layer1_hash_ledger` | 2/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `transit_corrupt_payload_verified` | `layer1_hash_ledger` | 2/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `transit_nan_weights_verified` | `layer1_hash_ledger` | 2/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `replay_duplicate_and_nonce_verified` | `layer1_hash_ledger` | 2/5 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `metadata_and_auth_tamper_verified` | `layer1_hash_ledger` | 2/5 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `poison_sign_flip_valid_hash_l1_only` | `layer1_hash_ledger` | 3/3 | 99.49% | 0.03% | 97.94% | 0.01% | -97.93 pp | +100.00 pp | +100.00 pp |
| `cnn1d_23f` | `poison_sign_flip_valid_hash_l123` | `three_layer_gate` | 2/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |
| `cnn1d_23f` | `poison_head_valid_hash_l1_only` | `layer1_hash_ledger` | 3/3 | 99.49% | 0.06% | 97.94% | 0.02% | -97.91 pp | +100.00 pp | +100.00 pp |
| `cnn1d_23f` | `poison_head_valid_hash_l123` | `three_layer_gate` | 2/3 | 99.49% | 99.50% | 97.94% | 98.01% | +0.07 pp | +0.00 pp | +0.00 pp |

---

## 5. Kết luận ranh giới `REQ-09` & Giới hạn trung thực

1. **Lớp 1 Hash/Ledger.** Chặn toàn bộ `8/8` ca sửa đổi đường truyền đã thử. Chặn toàn bộ `12/12` ca replay/metadata đã thử. Với lỗi lật bit số mũ, `mlp_23f` cải thiện `Macro-F1` `80.75% -> 95.86%` (+15.12 pp, `ΔFuzzy FNR` `+0.52 pp`, `ΔBenign FPR` `-11.82 pp`). Với lỗi lật bit số mũ, `cnn1d_23f` cải thiện `Macro-F1` `83.06% -> 98.01%` (+14.95 pp, `ΔFuzzy FNR` `-86.98 pp`, `ΔBenign FPR` `+0.31 pp`).
2. **Đầu độc có hash hợp lệ (`4/4` L1 bypass).** Khi client bị chiếm quyền đăng ký hash hợp lệ qua gateway lên sổ cái, `layer1_hash_ledger` cho qua toàn bộ `4/4` ca đầu độc có hash hợp lệ (sau tổng hợp, `Macro-F1` ở mức `0.00%` (`mlp_23f`) và `0.01%–0.02%` (`cnn1d_23f`)). Khi bật `three_layer_gate`, hệ thống cách ly `4/4` ca đầu độc (`Macro-F1` ở mức `95.86%` (`mlp_23f`) và `98.01%` (`cnn1d_23f`)). Kết quả này chỉ áp dụng cho các kịch bản đã thử.
3. **Các phần còn `PENDING`:**
   - Latency & bandwidth overhead (SEC-M05) remains PENDING_CFG_B_ONLINE_TELEMETRY (offline W09-A2 audit did not emit 3-layer round timing or bytes_tx/rx logs).
   - Ledger backend observed is 'marked_local_mock_v2' (compatible with PR #76 simulator, not yet production Hyperledger Fabric / asymmetric client signatures).
   - W09-A2 runs cover 1 offline FL round (round_id=2, K=3 clients x 512 train samples) with val-only probe of 2,000 samples (0 Gear/RPM samples in probe slice); multi-round and stratified 5-class probes belong to W10.
   - Official PASS/FAIL acceptance thresholds remain PENDING_MENTOR.
   - W09-A4 independent attack script outputs and live ClickUp verification remain PENDING.

### Mã SHA-256 đầu vào `W09-A2` đã xác minh
- `w09_a2_fl_integrity_matrix.csv`: `70e6908688b9ad04021be88fc08831980b6a1d6a9a1fdb5b840aaa96fd667a01`
- `w09_a2_fl_integrity_summary.json`: `05501c6cb927678a0780e4c690ff8c2c294627cd7ebafa54adb59a1705c30c3b`
- `w09_a2_verify_audit_log.jsonl`: `74e49fca1274f09ba60c5372ed3686455169a90f3c42e2456c384a74df2b0b6a`
