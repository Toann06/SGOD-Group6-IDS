# SGOD-P2-W04-A3 — Đặc tả Metrics Logger, Evaluate Script & Baseline Comparison

- **Mã nhiệm vụ:** `SGOD-P2-W04-A3`
- **Giai đoạn:** Phase 2 — Week 4 (`07/12/2026 – 13/12/2026`)
- **Cấu hình khóa:** [configs/w04_a3/experiment_config.json](../../configs/w04_a3/experiment_config.json) (`v1.0-locked`, hậu mốc chốt `06/12/2026`)
- **Nền tảng kế thừa:** `Phase2Evaluator` & `MetricsLogger` từ `SGOD-P1-W03-A3 V1.1` (Nguyễn Quốc Việt, `41/41` unit tests Đạt)

---

## 1. Kiến trúc Metrics Logger (`MetricsLogger`)

`MetricsLogger` ([training/w03_a3/phase2_evaluator.py](../../training/w03_a3/phase2_evaluator.py)) được nối qua script điều phối Phase 2 ([training/w04_a3/eval_cfg0_vs_cfga.py](../../training/w04_a3/eval_cfg0_vs_cfga.py)) để xuất song song 2 định dạng chuẩn hóa dòng **LF (`\n`)** kèm mã băm toàn vẹn **SHA-256**:

### 1.1. Lược đồ bảng CSV (19 cột chuẩn)
| Nhóm cột | Tên cột | Ý nghĩa & Ràng buộc |
|---|---|---|
| Định danh & Chế độ | `run_id`, `regime`, `feature_profile`, `n_features`, `task_mode` | Phân biệt rõ `CFG-0` vs `CFG-A_IID` / `CFG-A_NON_IID_ALPHA05`, cấu hình đặc trưng (`18`/`23`/`22`), chế độ (`multiclass`/`binary`). |
| Nguồn gốc & Kiểm soát | `origin`, `split`, `seed`, `is_mock_or_sample`, `sample_count` | `origin ∈ {MOCK, SYNTHETIC, B1_FIXTURE, REAL}`; `split ∈ {validation, test}`; gắn cờ `is_mock_or_sample` trung thực, không che giấu dữ liệu giả lập. |
| Chỉ số phân loại chính | `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1` | Làm tròn 6 chữ số thập phân; `macro_f1 = null` nếu thiếu lớp trong tập đánh giá. |
| Chỉ số an toàn IDS | `benign_fpr`, `attack_roc_auc`, `attack_average_precision` | Quy đổi nhị phân công bằng `P(Attack) = 1 - P(Benign)` từ xác suất đa lớp. |
| Hội tụ & Checkpoint | `best_round` | Vòng/epoch tối ưu chọn theo `max macro_f1`, hòa xét `min val_loss`. |

### 1.2. Lược đồ báo cáo JSON & Toàn vẹn SHA-256
Mỗi gói kết quả JSON bao gồm:
- `task`, `version` (`v1.0-locked`), `config_path`, `config_sha256`, `generated_at_utc`.
- `is_mock_or_sample`, `cfg_a_mode`, `scope_note`, `limitations` (ghi rõ phạm vi thực nghiệm, tránh suy diễn quá phạm vi).
- `comparison_csv` & `comparison_csv_sha256` (khớp byte-level với tệp CSV tương ứng).
- `runs[]`: gồm `comparability_envelope` (`task_mode`, `class_order`, `origin`, `split`, `checkpoint_frozen`, `sample_count`, `sample_ids_sha256`, `y_true_sha256`, `split_manifest_sha256`), `metrics` (kèm ma trận nhầm lẫn và `per_class` Precision/Recall/F1/FNR/FPR-OvR), `coverage`, `checkpoint`, `latency_ms` tách 3 lớp (`ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`).
- `comparisons[]`: kết quả đối chiếu `delta = candidate - baseline`, cờ `strictly_comparable` và danh sách `comparability_issues` (nếu có).
- `SHA256SUMS.txt`: tổng hợp mã băm SHA-256 cho toàn bộ tệp JSON/CSV xuất ra trong `results/w04_a3/`.

---

## 2. Evaluate Script & Cổng bảo vệ (`eval_cfg0_vs_cfga.py`)

### 2.1. Quy tắc nạp & kiểm định đầu vào
1. **Khóa cấu hình (`load_locked_experiment_config`)**: Bắt buộc `version == "v1.0-locked"`, `status == "LOCKED_PHASE2_V1_0"`, `origin_real_unlocked == True`, `pending_decisions == []`, đủ 8 quyết định `locked_decisions`, và thứ tự cột đặc trưng `b2_baseline_a_23` / `b2_baseline_b_22` đồng bộ `global_iat` theo A2.
2. **Nạp `.npz` an toàn (`allow_pickle=False`)**: Kiểm tra đủ mảng `y_true`, `y_pred`, `y_prob`, toàn bộ hữu hạn, nằm trong `[0, 1]`, tổng xác suất hàng sai lệch không quá `1e-4`, và chuẩn hóa lại ở `float64` để tránh sai số làm tròn `float32`.
3. **Cổng tập Kiểm thử (`test` gate)**: Bắt buộc `checkpoint_frozen=True` mới được phép đánh giá trên `split="test"`.
4. **Mở khóa `origin="REAL"`**: Chỉ được phép khi chạy với cấu hình khóa Phase 2 (`origin_real_unlocked=True`).
5. **Kiểm định so sánh công bằng (`are_runs_comparable`)**: Khi cả `CFG-0` và `CFG-A` đều là `origin="REAL"`, script bật `require_comparable=True` — lập tức báo lỗi nếu khác `task_mode`, `class_order`, `origin`, `split`, `sample_count`, `sample_ids_sha256`, `y_true_sha256`, hoặc `split_manifest_sha256`.

### 2.2. Lệnh thực thi chuẩn
```powershell
# Chạy mặc định W04: CFG-0 thật (A2 HCRL 100k) + CFG-A mock placeholder (gắn cờ trung thực)
python -B training/w04_a3/eval_cfg0_vs_cfga.py

# Khi có output CFG-A thật từ B3/C2 (tự động ép require_comparable=True)
python -B training/w04_a3/eval_cfg0_vs_cfga.py `
  --cfg-a-npz <path_to_cfga_test_predictions.npz> `
  --cfg-a-meta <path_to_cfga_meta.json> `
  --cfg-a-regime CFG-A_NON_IID_ALPHA05 `
  --cfg-a-real
```

---

## 3. Định nghĩa Baseline Comparison (Ma trận đối chứng Phase 2)

### 3.1. Các cặp đối chứng bắt buộc
| Mã đối chứng | Baseline | Candidate | Mục tiêu khoa học | Ràng buộc công bằng |
|---|---|---|---|---|
| **CMP-01 (`CFG-0` vs `CFG-A IID`)** | `CFG-0` (`B0_CFG0_CENTRALIZED`) | `CFG-A_IID` (`FedAvg`, `K=5`) | Đo khoảng cách hiệu năng khi chuyển từ huấn luyện tập trung sang Học liên kết phân bố đồng nhất. | Cùng tập Test khóa, cùng `split_manifest_sha256`, cùng 3 hạt giống `[42, 43, 44]`. |
| **CMP-02 (`CFG-0` vs `CFG-A Non-IID`)** | `CFG-0` (`B0_CFG0_CENTRALIZED`) | `CFG-A_NON_IID_ALPHA05` (`FedAvg`, `Dirichlet α=0.5`, `K=5`) | Định lượng mức suy giảm `ΔMacro-F1` và gia tăng `ΔBenign FPR` dưới lệch phân phối nhãn Non-IID. | Bắt buộc `strictly_comparable=True`, chia Client `Train-only` (0% rò rỉ Test). |
| **CMP-03 (`CAN ID Shortcut Ablation`)** | `b2_baseline_a_23` (có `can_id_int`) | `b2_baseline_b_22` (loại `can_id_int`) | Kiểm chứng mô hình có học đường tắt theo `CAN ID` hay thực sự học đặc trưng payload/IAT. | Cùng kiến trúc, cùng tập Test khóa, cùng hạt giống. |
| **CMP-04 (`Model Architecture`, W06)** | `MLPBaseline` (`frame_2d`) | `1D-CNN` / `LSTM` (`sequence_3d`) | So sánh hiệu năng phát hiện tấn công chuỗi thời gian so với baseline khung đơn. | Cùng ngân sách mẫu, cùng tập Test khóa, báo cáo `mean ± std` trên `[42, 43, 44]`. |

### 3.2. Quy ước tính Delta & Tiêu chí đánh giá
- Công thức chung: `delta_<metric> = candidate_metric - baseline_metric`.
  - **Càng cao càng tốt (`delta > 0` là cải thiện):** `macro_f1`, `weighted_f1`, `accuracy`, `attack_roc_auc`, `attack_average_precision`.
  - **Càng thấp càng tốt (`delta < 0` là cải thiện):** `benign_fpr`, `fnr` từng lớp tấn công (`dos`, `fuzzy`, `gear`, `rpm`), `ids_inference_ms`, `fl_communication_ms`.
- **Quy tắc chọn checkpoint:** Ưu tiên `max macro_f1` trên tập `validation`; nếu hòa xét `min val_loss`; `early_stopping_patience = 5`.
- **Phân tầng nguồn gốc nhãn (`DEC-005`):** Khi dữ liệu có cột `label_provenance`, tách riêng `observed_flag` so với `inferred_from_source` (loại `normal_run_data.txt` khỏi attack recall).

---

## 4. Kết quả kiểm chứng Tuần 4 (`results/w04_a3/`)

| Run ID | Regime | Origin | Mock? | Samples | Accuracy | Macro-F1 | Weighted-F1 | Benign FPR | Attack ROC-AUC | Attack AP |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `CFG0_MLP_HCRL_FRAME_18_S42` | `CFG-0` | `REAL` | `False` | `15,002` | `0.994067` | `0.972996` | `0.994198` | `0.006560` | `0.999601` | `0.998145` |
| `CFGA_FL_MOCK_HCRL_FRAME_18_S42` | `CFG-A_NON_IID_ALPHA05` | `SYNTHETIC` | `True` | `15,002` | `0.994067` | `0.972996` | `0.994198` | `0.006560` | `0.997638` | `0.981610` |

- **Khớp số liệu với A2:** Toàn bộ `accuracy`, `macro_f1`, `weighted_f1`, `benign_fpr` của `CFG-0` khớp tuyệt đối 6 chữ số thập phân với `results/w04_a2/real_hcrl_100k_train_summary.json`.
- **Ghi chú trung thực:** Dòng `CFGA_FL_MOCK_HCRL_FRAME_18_S42` là placeholder giả lập xác minh luồng xuất JSON/CSV và cổng kiểm định (`strictly_comparable = False`, lý do `mismatch:origin`). Khi B3/C2 bàn giao dự đoán FL thật ở Tuần 5, chỉ cần chạy lại với `--cfg-a-npz ... --cfg-a-real` để khóa đối chứng thật.

