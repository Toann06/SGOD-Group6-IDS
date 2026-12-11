# CHANGELOG — A3 (Phase 2 Week 5: `P2-W5-A3`)

## `[v0.1.0-partial]` — 2026-12-11 (Branch `feature/P2-W05-A3-metrics-v1-and-ablation`)

### Added
- **Metrics v1 & 3-Seed Engine (`w05_a3/src/metrics.py`):**
  - Cài đặt Accuracy, Precision, Recall, F1 (từng lớp, Macro, Micro, Weighted), `Benign FPR`, `Attack ROC-AUC` & `Attack AP` cho cả `binary` và `multiclass`.
  - Hỗ trợ chính sách `zero_division` cấu hình (`0.0`, `1.0`, `"warn"`, `"raise"`), ghi nhận tường minh lớp vắng mặt (`missing_in_true`, `missing_in_pred`) và không để `NaN` bị che giấu.
  - Khung tổng hợp 3-seed (`[42, 43, 44]`, `ddof=1`) tách riêng `observed` và `inferred`, cấm gộp chéo khác dataset/split/protocol, giữ `PARTIAL` / `MISSING` khi chưa đủ seed.
- **Confusion Matrix (`w05_a3/src/confusion_matrix.py`):**
  - Cố định trục `Actual` (hàng) × `Predicted` (cột), giữ đủ các lớp theo `class_order`, xuất CSV, JSON và PNG (counts + row-normalized).
- **Phase 2 Evaluator (`w05_a3/src/phase2_evaluator.py`):**
  - Cài đặt `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)` kiểm tra `checkpoint_frozen`, `checkpoint_sha256`, `model_signature`, `feature_profile`, `feature_order`, `n_features`, `class_order`, và `comparability_envelope` trên `.npz` (`allow_pickle=False`).
  - Đánh giá thực chứng baseline thật hiện có từ A2 W04 (`A2_W04_18F_S42_REAL_100K`, `15,002` mẫu) và ghi nhận trung thực `6/6` slot W05 `23f/22f` đang `MISSING_A2_ARTIFACT`.
- **CAN-ID Ablation & Feature Compatibility Audit (`w05_a3/src/can_id_ablation.py`):**
  - Xác thực cấu trúc `b2_baseline_a_23` (23 cột) vs `b2_baseline_b_22` (22 cột, loại bỏ duy nhất `can_id_int`).
  - Chặn hoán đổi `payload_changed_bytes` <-> `global_iat` (`FeatureCompatibilityError`) và tự động kiểm toán các blocker liên nhóm trong `FEATURE_COMPATIBILITY_ISSUES.md`.
- **Tests, Reports & Handover (`w05_a3/tests/`, `reports/`, `results/`):**
  - Bổ sung 4 bộ kiểm thử (`15/15 PASSED` trong `5.90s`), đối chiếu chính xác với `scikit-learn`.
  - Xuất `metrics_v1.csv`, `metrics_v1.json`, `three_seed_summary.{csv,json}`, `ablation_23f_vs_22f_summary.json`, Confusion Matrix CSV/JSON/PNG, `SHA256SUMS.txt` và gói bàn giao A4/Mentor.

### Audit & Polish (`2026-12-11`)
- Hiệu đính `Weighted Precision` trong `METRICS_V1.md` khớp chính xác `0.994520` với `metrics_v1.json` (`per_class`) và bổ sung trực tiếp `precision_weighted`, `recall_weighted` vào schema kết quả JSON.
- Bổ sung `evaluator_runtime` (`torch_available`, `reads_precomputed_npz`, `checkpoint_inference_executed`, `checkpoint_verification_mode`) và kiểm chứng 4 chiều `FeatureSpec` (`configs/w04_a3`, `configs/w04_a2`, `src/a2_input_spec/feature_config.py`, `src/preprocessing/feature_extraction.py`) trong `can_id_ablation.py` & `test_ablation.py`.
- Chuẩn hóa kết thúc dòng (`git diff --check` exit `0`) và tạo thư mục bàn giao `SGOD_PHASE2_W5_A3_METRICS_V1_ABLATION` sẵn sàng cho Reviewer A2 / Google Drive.
