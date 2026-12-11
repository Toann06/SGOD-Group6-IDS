# SGOD-P2-W5-A3 — NGHIÊN CỨU ABLATION LOẠI BỎ CAN ID (`b2_baseline_a_23` VS `b2_baseline_b_22`)

| Thuộc tính | Giá trị xác minh thực tế |
|---|---|
| **Baseline-A (`23f`)** | `b2_baseline_a_23` (có `can_id_int`) |
| **Baseline-B (`22f`)** | `b2_baseline_b_22` (loại bỏ `can_id_int`) |
| **Nguồn FeatureSpec đối chiếu** | `configs/w04_a3/experiment_config.json` (`v1.0-locked`), `configs/w04_a2/mlp_baseline_config.json`, `src/a2_input_spec/feature_config.py`, `src/preprocessing/feature_extraction.py` |
| **Trạng thái kiểm tra cấu trúc** | **PASS** — `validate_ablation_feature_pair()` xác nhận loại đúng 1 cột duy nhất `can_id_int`, giữ nguyên thứ tự tương đối 22 cột còn lại |
| **Trạng thái thực nghiệm (`.npz`)** | **`PARTIAL_WAITING_FOR_A2_CHECKPOINTS`** (`0/3` cặp `23f/22f` thực tế được bàn giao trên `main`) |

---

## 1. Phân tích Cấu trúc Đặc trưng (`FeatureSpec` Verification)

### 1.1. Bảng đối chiếu từng vị trí cột (`0..22`)

| Chỉ số `23f` | Tên cột `b2_baseline_a_23` | Chỉ số `22f` | Tên cột `b2_baseline_b_22` | Vai trò trong CAN IDS | Trạng thái Ablation |
|---:|---|---:|---|---|---|
| `0` | `can_id_int` | — | *(Bị loại bỏ)* | Định danh CAN Arbitration ID (nguy cơ shortcut `K3`) | **Removed (`-1` feature)** |
| `1` | `dlc` | `0` | `dlc` | Data Length Code (`0..8`) | Giữ nguyên thứ tự |
| `2..9` | `data_0..data_7` | `1..8` | `data_0..data_7` | 8 byte payload CAN | Giữ nguyên thứ tự |
| `10..17` | `payload_mask_0..payload_mask_7` | `9..16` | `payload_mask_0..payload_mask_7` | Mặt nạ phân biệt byte `0x00` thật vs padding ngoài DLC | Giữ nguyên thứ tự |
| `18` | `inter_arrival_time` | `17` | `inter_arrival_time` | Khoảng cách thời gian giữa 2 khung **cùng CAN ID** | Giữ nguyên thứ tự |
| `19` | `global_iat` | `18` | `global_iat` | Khoảng cách thời gian giữa 2 khung **bất kỳ trên bus** | Giữ nguyên thứ tự |
| `20` | `can_id_freq_1s` | `19` | `can_id_freq_1s` | Số khung cùng CAN ID trong cửa sổ nhân quả `1s` | Giữ nguyên thứ tự |
| `21` | `rolling_mean_iat` | `20` | `rolling_mean_iat` | Trung bình trượt 10 IAT gần nhất (cùng CAN ID) | Giữ nguyên thứ tự |
| `22` | `rolling_std_iat` | `21` | `rolling_std_iat` | Độ lệch chuẩn trượt 10 IAT gần nhất (cùng CAN ID) | Giữ nguyên thứ tự |

- **Kết luận cấu trúc:** `b2_baseline_b_22` loại bỏ **duy nhất** `can_id_int`, không thêm cột lạ và bảo toàn chính xác thứ tự tương đối 22 đặc trưng còn lại (`relative_order_preserved = True`).
- **Ràng buộc chống sai lệch:** Module `w05_a3/src/can_id_ablation.py` kiểm tra nghiêm ngặt: nếu cấu hình đầu vào chứa `payload_changed_bytes` (xung đột lịch sử từ `P1-W3-A3`) thay cho `global_iat` hoặc đổi thứ tự/thiếu cột, hệ thống lập tức ném `FeatureCompatibilityError` và không tự động ép hoặc hoán đổi.

---

## 2. Đối chiếu Preprocessing, Scaler và Metadata

1. **Tầng trích xuất (`src/preprocessing/feature_extraction.py`):**
   - B2 xuất đủ 5 cột temporal (`TEMPORAL_FEATURES` gồm `inter_arrival_time`, `global_iat`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`) theo thứ tự hoàn toàn khớp `configs/w04_a3/experiment_config.json` (`v1.0-locked`) và `configs/w04_a2/mlp_baseline_config.json`.
   - **Lưu ý dữ liệu thiếu ở đầu đoạn:** B2 để `NaN` ở frame đầu tiên của mỗi CAN ID/segment cho `inter_arrival_time`, `global_iat`, `rolling_std_iat` → A2/B2 phải áp dụng `train-only imputer` / `NaN` handling nhất quán trên cả `23f` và `22f`.
2. **Tầng C1/C2 (`src/dataloader.py`, `src/w3_c1.py`):**
   - **Blocker thực tế:** Pipeline `W3-C1` và `W4-C1 DataLoader` hiện chỉ hỗ trợ profile **`hcrl_frame_18` (`18` cột)** (`iat_scaled` nằm tách trong `timing.csv`). Do đó chưa có xuất bản tensor HCRL thật `23f`/`22f` từ nhánh C1/C2 để A2 train trực tiếp nếu không đi qua tầng `feature_extraction.py` của B2.
3. **Chính sách chuẩn hóa (`scaler_policy`):**
   - `configs/w04_a3/experiment_config.json` ghi `fixed_protocol_scaling`, trong khi `configs/w04_a2/mlp_baseline_config.json` và `mlp_hcrl_frame_18_real_100k.meta.json` vẫn ghi `"PENDING_MENTOR"`. Khi A2 bàn giao cặp `23f/22f`, cả hai profile phải dùng cùng một `scaler_policy`, cùng `split_manifest_sha256` và cùng `y_true_sha256` mới qua cổng `require_comparable=True`.

---

## 3. So sánh Hiệu năng Thực nghiệm (`23f vs 22f`) & Giới hạn Hiện tại

| Thành phần so sánh | Trạng thái hiện tại | Kết quả `Delta (22f - 23f)` | Giải thích |
|---|---|---|---|
| `Accuracy`, `Precision`, `Recall`, `F1-Macro`, `F1-Weighted` | `PARTIAL_WAITING_FOR_A2_CHECKPOINTS` | `N/A` *(chưa có dữ liệu thực)* | Repo `main` hiện chỉ có `real_hcrl_100k_test_predictions.npz` (`18f`, 5 lớp, `seed=42`). |
| `Confusion Matrix Delta` (`22f - 23f`) | `PARTIAL_WAITING_FOR_A2_CHECKPOINTS` | `N/A` | Không được ghép chéo `18f` (`5` lớp `REAL`) với `mlp_b2_baseline_b_22_smoke` (`2` lớp `SYNTHETIC`, `18` mẫu, không có `.npz`). |
| Kiểm thử cơ chế tính delta | **PASSED (`test_ablation.py`)** | Xác minh trên fixture tổng hợp có kiểm soát | `run_can_id_ablation()` tính chính xác `delta_accuracy`, `delta_f1_macro`, `delta_benign_fpr`, `per_class_deltas` và `confusion_matrix_delta` khi có cặp run `strictly_comparable=True`. |

### Rủi ro & Tác động dự kiến khi loại bỏ `can_id_int` (Cơ sở phân tích kỹ thuật trước thực nghiệm)
- **Vì sao cần thực hiện Ablation này (`B1 K3` & `B2 feature_extraction_spec_v1.md`):**
  1. B1 Tuần 3 (`K3`) chỉ ra trong HCRL Car-Hacking đơn lẻ, một số tấn công (như DoS với ID cố định `0x0000`, RPM/gear spoofing theo ID đặc trưng) khiến mô hình có xu hướng học **đường tắt theo CAN ID** (`can_id_int`) thay vì học bản chất payload và nhịp độ thời gian.
  2. Khi loại bỏ `can_id_int` ở `b2_baseline_b_22`, mô hình **vẫn giữ `inter_arrival_time`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`** (tính trên từng nhóm CAN ID) cộng với `global_iat`, `dlc`, `data_0..7`, `payload_mask_0..7`. Do vậy mức sụt giảm dự kiến tập trung vào các lớp spoofing phụ thuộc mạnh vào danh tính ID nhưng độ khái quát hóa sang xe CAN mới có bảng gán ID khác sẽ cao hơn.
  3. **Khẳng định trung thực:** Mức chênh lệch định lượng cụ thể (`ΔAccuracy`, `ΔMacro-F1`, `ΔFuzzy Recall`, `ΔBenign FPR`) chỉ được công bố sau khi A2 bàn giao đủ `6` tệp `.npz` (`23f/22f` × seeds `42, 43, 44`) dự kiến ngày `17/12/2026`.
