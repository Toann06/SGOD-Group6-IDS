# BÁO CÁO XUNG ĐỘT & TƯƠNG THÍCH ĐẶC TRƯNG (`FEATURE_COMPATIBILITY_ISSUES.md`)

> Tài liệu này ghi nhận toàn bộ xung đột, điểm chưa đồng bộ và blocker ảnh hưởng trực tiếp tới đánh giá `Metrics v1`, `3-Seed` và `CAN-ID Ablation (23f vs 22f)` của **P2-W5-A3**, phát hiện tự động bởi `audit_feature_compatibility()` (`w05_a3/src/can_id_ablation.py`) và đối chiếu trực tiếp mã nguồn trên nhánh `main` (`4e3ba7d`).

---

## 1. Bảng Tổng hợp Vấn đề Tương thích

| ID | Mức độ | Profile bị ảnh hưởng | Tên Feature / Trường | Nguồn tài liệu / Mã nguồn | Trạng thái | Nhóm cần xác nhận |
|---|---|---|---|---|---|---|
| `FC_LEGACY_B2_BASELINE_A_23` / `_B_22` | **HIGH** | `b2_baseline_a_23`, `b2_baseline_b_22` | `payload_changed_bytes` vs `global_iat` | `P1-W3-A3/configs/w03_a3/experiment_config.json` (L67–71, L97–101) vs `configs/w04_a3/experiment_config.json` & `src/preprocessing/feature_extraction.py` | `OPEN_LEGACY_FILE` *(đã sửa ở W04, còn tồn tại ở tệp W03 legacy)* | `A3` / `A2` |
| `FC_C1_DATALOADER_18F_ONLY` | **HIGH** | `b2_baseline_a_23`, `b2_baseline_b_22` | 5 temporal features (`inter_arrival_time`, `global_iat`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`) | `src/dataloader.py`, `src/w3_c1.py`, `docs/W4-C1.md` | **BLOCKER** | `C1` & `A2` & `B2` |
| `FC_MISSING_W05_A2_6_NPZ` | **HIGH** | `b2_baseline_a_23`, `b2_baseline_b_22` (`seeds 42,43,44`) | Toàn bộ dự đoán `.npz` & checkpoint `.pt` Tuần 5 | `w05_a3/config/evaluation_config.json` (`results/w05_a2/`, `checkpoints/w05_a2/`) | **BLOCKER** *(theo lịch nhận `17/12/2026`)* | `A2` |
| `FC_SCALER_POLICY_STATUS` | **MEDIUM** | `b2_baseline_a_23`, `b2_baseline_b_22` | `scaler_policy` | `configs/w04_a2/mlp_baseline_config.json` (`"PENDING_MENTOR"`) vs `configs/w04_a3/experiment_config.json` (`"fixed_protocol_scaling"`) | `PENDING_MENTOR` | `Mentor` & `A1` / `A2` |
| `FC_W04_22F_SMOKE_ONLY_NO_23F_OR_MULTICLASS` | **MEDIUM** | `b2_baseline_b_22` | Checkpoint 22f W04 (`SYNTHETIC`, `binary`) | `checkpoints/w04_a2/mlp_b2_baseline_b_22_smoke.meta.json` | **BLOCKER** | `A2` |

---

## 2. Phân tích Chi tiết & Quy tắc An toàn

1. **`global_iat` vs `payload_changed_bytes` (Cảnh báo bắt buộc):**
   - Tệp `P1-W3-A3/configs/w03_a3/experiment_config.json` ở Tuần 3 liệt kê `"payload_changed_bytes"` ở vị trí cuối của `b2_baseline_a_23` và `b2_baseline_b_22`.
   - Trong mã nguồn thực tế của B2 (`src/preprocessing/feature_extraction.py`), A2 (`src/a2_input_spec/feature_config.py`, `configs/w04_a2/mlp_baseline_config.json`) và bản khóa W04 A3 (`configs/w04_a3/experiment_config.json`), 5 đặc trưng thời gian là: `["inter_arrival_time", "global_iat", "can_id_freq_1s", "rolling_mean_iat", "rolling_std_iat"]`.
   - **Cách xử lý của A3 W05:** Không tự ý thay thế hoặc hoán đổi hai cột này. Nếu phát hiện `payload_changed_bytes` trong bất kỳ cấu hình/metadata đầu vào nào, `validate_ablation_feature_pair()` ném `FeatureCompatibilityError` ngay lập tức.

2. **Thiếu luồng xuất 23f/22f từ C1/C2 (`FC_C1_DATALOADER_18F_ONLY`):**
   - `W3-C1` và `W4-C1 DataLoader` hiện khóa cứng `hcrl_frame_18` (`18` cột); `timing.csv` chỉ xuất `iat_scaled` chứ không tạo 5 đặc trưng `TEMPORAL_FEATURES` của B2.
   - Cần xác nhận lộ trình với C1/B2/A2: để A2 train được `23f` và `22f` cho hạn `17/12/2026`, A2 phải đọc từ pipeline trích xuất `TEMPORAL_FEATURES` của B2 (kèm thống nhất xử lý `NaN` đầu segment ở `inter_arrival_time`, `global_iat`, `rolling_std_iat`) hoặc C1 mở rộng exporter.

3. **Không trộn dữ liệu W04 smoke 22f với 18f thật:**
   - Checkpoint `mlp_b2_baseline_b_22_smoke` ở W04 dùng dữ liệu giả lập `SYNTHETIC`, tác vụ `binary` (`2` lớp), không có `.npz` và không có đối tác `23f`. `Phase2Evaluator(..., require_comparable=True)` chặn tuyệt đối việc so sánh chéo giữa mô hình này với `mlp_hcrl_frame_18_real_100k` (`REAL`, `multiclass` 5 lớp, `15,002` mẫu).
