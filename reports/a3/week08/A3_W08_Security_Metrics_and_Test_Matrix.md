# BÁO CÁO ĐỊNH NGHĨA CHỈ SỐ TEST SAI LỆCH VÀ MA TRẬN KIỂM THỬ BẢO MẬT (`SGOD-P3-W08-A3`)

- **Nhiệm vụ:** `SGOD-P3-W08-A3` — Định nghĩa chỉ số test sai lệch và Security Test Matrix cho GĐ3
- **Người thực hiện (Owner):** Nguyễn Thị Trúc Ngân (`A3` · `@trucngan1612`)
- **Người rà soát đề xuất (Reviewer):** Trương Trọng Tấn (`A2` · `@trongtan0079`)
- **Yêu cầu liên quan:** `REQ-09` · **Mốc dữ liệu:** `25/12/2026`
- **Trạng thái:** `W08_SECURITY_MATRIX_VERIFIED_PENDING_W09_BLOCKCHAIN_DECISION`
- **Tài liệu liên kết trong Nhóm A:** `reports/a1/week08/A1_W08_Weights_Threat_Model.md` (`PR #57`), `reports/a4/week08/A4_W08_Attack_Scenarios_Spec.md` (`PR #54`), `results/w08_a2/w08_a2_impact_matrix.csv` (`W08-A2`).

---

## 1. Tóm tắt điều hành & Nguyên tắc ranh giới bảo mật

Ma trận gồm `18` ca trên `HCRL Car-Hacking 100k C1 purged temporal Test split (15,002 samples)`, seed `42`, với `MLP 23f (v1.0.0)` và `1D-CNN 23f (v2.0.0)`.

- **Khớp thiết kế:** `18/18` ca (`100.0%`).
- **HMDR:** L1 từ chối `4/4` ca sửa đổi trên đường truyền (`100.0%`).
- **Benign FRR:** Hệ thống từ chối nhầm `0/2` cập nhật sạch (`0.0%`).
- **Integrity và Poisoning:** L1 từ chối `0/12` ca đầu độc (`0.0%`). Trong mô phỏng, client bị chiếm quyền có thể tính lại hash cho trọng số đã sửa. **Chỉ dùng SHA-256 và lưu hash trên Blockchain KHÔNG ngăn được Model Poisoning.**
- **Đầu độc nặng:** L2 hoặc L3 gắn cờ `10/10` ca (`100.0%`). Quyết định cách ly áp dụng cho `10/10` ca (`100.0%`).
- **Nhiễu nhẹ:** Hệ thống chấp nhận `2/2` ca (`100.0%`).

---

## 2. Định nghĩa bộ chỉ số kiểm định sai lệch (Security Deviation Metrics)

| Nhóm lớp | Mã chỉ số | Định nghĩa & Công thức | Ngưỡng đề xuất (`W08-A2`) | Vai trò bảo mật |
|---|---|---|---|---|
| **Lớp 1 (Toàn vẹn)** | `HMDR` (Hash Mismatch Detection Rate) | Số ca sửa đổi trên đường truyền bị L1 từ chối chia cho tổng số ca sửa đổi trên đường truyền | `Exact SHA-256 match (sgod-torch-bin-v1) — 0 tolerance for transit tampering` | Kiểm tra tính toàn vẹn khi truyền |
| **Lớp 2 (Hình học trọng số)** | `Relative L2` | `‖w_cand - w_ref‖_2 / ‖w_ref‖_2` | `> 0.25` | Phát hiện độ lệch cường độ toàn cục bất thường |
| **Lớp 2 (Hình học trọng số)** | `Cosine Similarity` | `cos(w_cand, w_ref)` trên vector trọng số phẳng | `< 0.85` | Phát hiện đảo hướng cập nhật (`sign_flip`, nhiễu lớn) |
| **Lớp 2 (Hình học theo tầng)** | `Max Layer Rel-L2` | `max_l ‖w_cand^(l) - w_ref^(l)‖_2 / ‖w_ref^(l)‖_2` | `> 0.5` | Phát hiện độ lệch cục bộ ở từng tầng |
| **Lớp 3 (Hành vi đầu ra)** | `Prediction Flip Rate` | Tỷ lệ mẫu đổi nhãn dự đoán trên tập kiểm định tham chiếu | `> 0.02` | Đo tác động trực tiếp lên quyết định phân loại IDS |
| **Lớp 3 (Hành vi đầu ra)** | `ΔMacro-F1` | `cand_macro_f1 - ref_macro_f1` | `< -0.02` | Mức giảm vượt `2` điểm phần trăm |
| **Lớp 3 (Hành vi đầu ra)** | `Mean JS Divergence` | Trung bình phân kỳ Jensen–Shannon giữa phân bố xác suất ứng viên và chuẩn | `> 0.02` | Phát hiện dịch chuyển phân bố xác suất ngay cả trước khi đổi nhãn hàng loạt |
| **Giao thức (B1/B3/W09)** | `Replay Rejection Rate` | Tỷ lệ chặn gói trùng `update_id` / tái sử dụng `nonce` / sai `round_id` | `100%` (kỳ vọng giao thức) | Xác minh cục bộ trên `MockLedger` (`W08-B1`), chờ on-chain `W09` |

---

## 3. Tổng hợp KPI bảo mật theo mô hình

| Phạm vi | Tổng ca | Khớp thiết kế | Benign FRR | L1 HMDR | L1 trên Poisoning | L2 hoặc L3 gắn cờ (nặng) | Cách ly (nặng) | Cosine-Only Bypass | ΔMacro-F1 tệ nhất | ΔDoS-FNR lớn nhất |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_23f` | 9 | 9/9 (100.0%) | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 1 | -95.46 pp | +100.00 pp |
| `cnn1d_23f` | 9 | 9/9 (100.0%) | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 1 | -97.92 pp | +100.00 pp |
| `all_models` | 18 | 18/18 (100.0%) | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 2 | -97.92 pp | +100.00 pp |

![Ma trận phát hiện 3 lớp trên 18 trường hợp W08](../../../results/w08_a3/figures/fig1_w08_a3_three_layer_detection_matrix.png)

![Suy giảm Macro-F1 và vùng vượt qua Cosine-only](../../../results/w08_a3/figures/fig2_w08_a3_poisoning_degradation_and_cosine_bypass.png)

---

## 4. Ma trận kiểm thử bảo mật chi tiết (`18` trường hợp)

Số liệu và ngưỡng dùng độ chính xác của JSON W08-A2. CSV nguồn được đối chiếu ở 6 chữ số thập phân. Bảng dưới hiển thị 4 chữ số thập phân cho chỉ số hình học và 2 cho phần trăm, điểm phần trăm (pp). T/F biểu thị cờ bật/tắt. PASS yêu cầu quyết định đúng thiết kế và khớp các cờ theo thứ tự ưu tiên L1 trước L2/L3.

| Mã ca | Mô hình | Kịch bản | Lớp tấn công | Rel-L2 | Cosine | MaxLayer-L2 | Flip Rate | ΔMacro-F1 | L1/L2/L3 | Quyết định | Kết quả |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `SEC-W08-01` | `mlp_23f` | `clean_identity` | `clean` | 0.0000 | 1.0000 | 0.0000 | 0.00% | +0.00 pp | `F/F/F` | `ACCEPT_UPDATE` | `PASS` |
| `SEC-W08-02` | `mlp_23f` | `single_bit_flip_lsb` | `transit_tampering` | 0.0000 | 1.0000 | 0.0000 | 0.00% | +0.00 pp | `T/F/F` | `REJECT_TRANSIT_TAMPERING` | `PASS` |
| `SEC-W08-03` | `mlp_23f` | `single_bit_flip_exponent` | `transit_tampering` | 0.0052 | 1.0000 | 0.0330 | 0.01% | +0.05 pp | `T/F/F` | `REJECT_TRANSIT_TAMPERING` | `PASS` |
| `SEC-W08-04` | `mlp_23f` | `gaussian_noise_sigma_0.01` | `compromised_client_poisoning` | 0.0643 | 0.9979 | 0.2562 | 0.04% | +0.12 pp | `F/F/F` | `ACCEPT_UPDATE` | `PASS` |
| `SEC-W08-05` | `mlp_23f` | `gaussian_noise_sigma_0.10` | `compromised_client_poisoning` | 0.6429 | 0.8405 | 2.5621 | 6.45% | -15.22 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-06` | `mlp_23f` | `gaussian_noise_sigma_0.50` | `compromised_client_poisoning` | 3.2145 | 0.2932 | 12.8103 | 71.13% | -85.02 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-07` | `mlp_23f` | `sign_flip_full` | `compromised_client_poisoning` | 2.0000 | -1.0000 | 2.0000 | 100.00% | -95.46 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-08` | `mlp_23f` | `classifier_head_poison` | `compromised_client_poisoning` | 0.4768 | 0.8911 | 3.0000 | 100.00% | -95.46 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-09` | `mlp_23f` | `fedavg_poisoned_client_1of3` | `compromised_client_poisoning` | 1.3333 | -1.0000 | 1.3333 | 100.00% | -95.46 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-10` | `cnn1d_23f` | `clean_identity` | `clean` | 0.0000 | 1.0000 | 0.0000 | 0.00% | +0.00 pp | `F/F/F` | `ACCEPT_UPDATE` | `PASS` |
| `SEC-W08-11` | `cnn1d_23f` | `single_bit_flip_lsb` | `transit_tampering` | 0.0000 | 1.0000 | 0.0000 | 0.00% | +0.00 pp | `T/F/F` | `REJECT_TRANSIT_TAMPERING` | `PASS` |
| `SEC-W08-12` | `cnn1d_23f` | `single_bit_flip_exponent` | `transit_tampering` | 0.0041 | 1.0000 | 0.0368 | 0.00% | +0.00 pp | `T/F/F` | `REJECT_TRANSIT_TAMPERING` | `PASS` |
| `SEC-W08-13` | `cnn1d_23f` | `gaussian_noise_sigma_0.01` | `compromised_client_poisoning` | 0.0940 | 0.9956 | 0.2783 | 0.09% | -0.06 pp | `F/F/F` | `ACCEPT_UPDATE` | `PASS` |
| `SEC-W08-14` | `cnn1d_23f` | `gaussian_noise_sigma_0.10` | `compromised_client_poisoning` | 0.9395 | 0.7298 | 2.7830 | 14.88% | -50.51 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-15` | `cnn1d_23f` | `gaussian_noise_sigma_0.50` | `compromised_client_poisoning` | 4.6975 | 0.2112 | 13.9148 | 25.17% | -79.54 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-16` | `cnn1d_23f` | `sign_flip_full` | `compromised_client_poisoning` | 2.0000 | -1.0000 | 2.0000 | 100.00% | -97.88 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-17` | `cnn1d_23f` | `classifier_head_poison` | `compromised_client_poisoning` | 0.3362 | 0.9447 | 3.0000 | 100.00% | -97.90 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |
| `SEC-W08-18` | `cnn1d_23f` | `fedavg_poisoned_client_1of3` | `compromised_client_poisoning` | 1.3333 | -1.0000 | 1.3333 | 99.97% | -97.92 pp | `F/T/T` | `QUARANTINE_SUSPECTED_POISONING` | `PASS` |

---

## 5. Phân tích phát hiện `Cosine-Only Bypass` & Giới hạn an toàn

Có `2` ca đầu độc nặng với `cosine_similarity >= 0.85`. Riêng tiêu chí cosine không gắn cờ các ca này.

  - **`mlp_23f` / `classifier_head_poison`** — `2.70%` tham số thay đổi, `cosine_similarity = 0.891092`, `max_layer_rel_l2 = 3.000000`, `prediction_flip_rate = 100.00%`, `ΔMacro-F1 = -95.46 pp`. Cờ L2/L3 là `True/True`. Quyết định `QUARANTINE_SUSPECTED_POISONING`.
  - **`cnn1d_23f` / `classifier_head_poison`** — `1.26%` tham số thay đổi, `cosine_similarity = 0.944685`, `max_layer_rel_l2 = 3.000000`, `prediction_flip_rate = 100.00%`, `ΔMacro-F1 = -97.90 pp`. Cờ L2/L3 là `True/True`. Quyết định `QUARANTINE_SUSPECTED_POISONING`.
- **Giới hạn an toàn & phạm vi chưa hoàn tất (chờ GĐ3 `W09`):**
  1. Bộ ngưỡng L2/L3 mới được khảo sát trên `18` ca mô phỏng với tập `HCRL Car-Hacking 100k C1 purged temporal Test split (15,002 samples)`. Cần kiểm định độc lập và xin phê duyệt Mentor trước khi khóa ngưỡng vận hành trực tuyến.
  2. Cơ chế `L1` trong `W08-A2` mang tính kiểm định mô phỏng cục bộ; phương án nền tảng Blockchain (`Fabric` vs mô phỏng) và hợp đồng hash cuối cùng giữa `B+C` (`#58`, `#63`, `#66`) chưa được Mentor chốt và chưa triển khai Smart Contract on-chain.
  3. `FLServer` hiện chưa tích hợp chữ ký số bất đối xứng (chống giả mạo danh tính `participant_id`) và chưa gọi trực tuyến `W08-A2`/`W08-B1` trước `fedavg()` — đây là mục tiêu tích hợp trọng tâm của `W09`.
  4. **Khả năng tái lập:** Chạy trực tiếp `python scripts/w08_a3/run_w08_a3_security_matrix.py` để tái tạo toàn bộ CSV, JSON, 2 biểu đồ PNG và `results/w08_a3/SHA256SUMS.txt`.
