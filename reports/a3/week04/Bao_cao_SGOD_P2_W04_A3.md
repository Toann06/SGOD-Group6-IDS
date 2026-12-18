# BÁO CÁO KỸ THUẬT: THIẾT KẾ METRICS LOGGER, EVALUATE SCRIPT & ĐỊNH NGHĨA BASELINE COMPARISON

| Thuộc tính | Thông tin chi tiết |
|---|---|
| **Đề tài** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ** | `SGOD-P2-W04-A3` (Giai đoạn 2 — Tuần 4: `07/12/2026 – 13/12/2026`) |
| **Hạng mục** | Thiết kế Metrics Logger & Evaluate Script, khóa `experiment_config.json (v1.0-locked)` và định nghĩa Baseline Comparison (`CFG-0 vs CFG-A`) |
| **Phiên bản & Ngày lập** | `v1.0-locked` — Ngày `08/12/2026` |
| **Nhánh tích hợp** | `feature/P2-W04-A3-eval-integration` (từ `origin/main`) |
| **Trạng thái kiểm thử** | **47/47 PASSED** (`41/41` W03 A3 gốc + `6/6` W04 A3 tích hợp) |

---

## 1. Mục tiêu và Phạm vi Tuần 4 (`SGOD-P2-W04-A3`)

Nhiệm vụ `SGOD-P2-W04-A3` hoàn thiện 4 đầu mục cốt lõi nhằm đưa khung đánh giá Giai đoạn 1 của A3 (Nguyễn Quốc Việt, `V1.1`) vào vận hành thực tế cho Giai đoạn 2:

1. **Tiếp nhận & tích hợp `Phase2Evaluator` + `MetricsLogger`:** Đưa toàn bộ mã nguồn đánh giá chuẩn (`training/w03_a3/`, `configs/w03_a3/`, `tests/w03_a3/`, `results/w03_a3/`, `docs/w03_a3/`, `reports/a3/week03/`) vào đúng cấu trúc gốc không xung đột của kho `SGOD-Group6-IDS`, xác minh giữ nguyên **41/41** kiểm thử đơn vị Đạt.
2. **Chốt cấu hình thực nghiệm trung tâm `experiment_config.json` bản `v1.0-locked`:** Đóng toàn bộ 8 quyết định mở sau mốc `06/12/2026` (`D-01`, `D-02`, `DEC-002..005`, `DEC-007`, `DEC-008`), mở khóa `origin = "REAL"` cho Giai đoạn 2 và đồng bộ thứ tự đặc trưng `global_iat` với A2 (`mlp_baseline_config.json`).
3. **Thiết kế Evaluate Script nối trực tiếp đầu ra `CFG-0` & `CFG-A`:** Xây dựng `training/w04_a3/eval_cfg0_vs_cfga.py` và `training/w04_a3/locked_config_loader.py` nối thẳng vào đầu ra dự đoán thật của A2 (`results/w04_a2/real_hcrl_100k_test_predictions.npz`, `15,002` mẫu Kiểm thử) và cung cấp giao diện adapter chuẩn cho `CFG-A` (Federated Learning).
4. **Định nghĩa chuẩn Baseline Comparison & xuất JSON/CSV kèm SHA-256:** Thiết lập 4 cặp đối chứng bắt buộc (`CMP-01` → `CMP-04`), quy ước dấu `delta`, và xuất bộ JSON/CSV chuẩn hóa dòng LF kèm `SHA256SUMS.txt`.

---

## 2. Thiết kế `experiment_config.json` bản `v1.0-locked`

Cấu hình khóa lưu tại `configs/w04_a3/experiment_config.json` và được kiểm định tự động qua `load_locked_experiment_config()` (`training/w04_a3/locked_config_loader.py`).

### 2.1. Tổng hợp 8 quyết định đã khóa (`locked_decisions`)

| Mã quyết định | Nội dung chốt (`v1.0-locked`) | Trạng thái |
|---|---|---|
| **D-01** | `HCRL_Car_Hacking` là tập dữ liệu chính Giai đoạn 2; duy trì `can-train-and-test (CC BY 4.0)` làm phương án dự phòng. | `LOCKED_FOR_PHASE2_EXECUTION` |
| **D-02** | `MLPBaseline` (`LayerNorm`, hidden `[128, 64]`) cho baseline Tuần 4–5; đối sánh `1D-CNN/LSTM` ở Tuần 6. | `LOCKED` |
| **DEC-002** | Chính sách phần đuôi trùng lặp: `shared_tail_policy = "exclude"` (tránh lỗi `K2` gây 0% tấn công tập Test). | `LOCKED` |
| **DEC-003** | Chế độ chính: `multiclass` 5 lớp (`normal=0, dos=1, fuzzy=2, gear=3, rpm=4`); quy đổi nhị phân `P(Attack) = 1 - P(Benign)`. | `LOCKED` |
| **DEC-004** | Phân hoạch Client `Train-only` sau chia tập thời gian toàn cục; mặc định `K = 5` (hỗ trợ `K = 3..5`), `IID` và `Dirichlet Non-IID (α = 0.5)`. | `LOCKED` |
| **DEC-005** | Chuẩn `label_provenance`: `observed_flag` / `inferred_from_source` (hỗ trợ tương thích ngược `observed` / `inferred`). | `LOCKED` |
| **DEC-007** | Hồ sơ đặc trưng mặc định W04: `hcrl_frame_18` (`18` cột); cặp ablation `b2_baseline_a_23` vs `b2_baseline_b_22` đồng bộ `global_iat` theo A2. | `LOCKED` |
| **DEC-008** | `Purged Temporal Split` tỷ lệ `70 / 15 / 15` kèm vùng đệm `purge_gap_frac = 0.01` (`1%`). | `LOCKED` |

### 2.2. Các ràng buộc bất biến của bộ kiểm định khóa
- Bắt buộc `version == "v1.0-locked"`, `status == "LOCKED_PHASE2_V1_0"`, `origin_real_unlocked == True`, `pending_decisions == []`.
- Cấm tuyệt đối 13 cột rò rỉ dữ liệu (`timestamp`, `record_id`, `source_node`, `flag_raw`, `label`, `attack_type`, `source_file`, `source_line`, `label_provenance`, `segment_id`, `split`, `extra_field`, `is_shared_tail`) xuất hiện trong `feature_order`.
- Bắt buộc khai báo cả hai chế độ thực nghiệm `CFG-0` (`B0_CFG0_CENTRALIZED`) và `CFG-A` (`B1_CFG_A_FL_FEDAVG`).

---

## 3. Thiết kế Metrics Logger & Evaluate Script

### 3.1. Lược đồ Metrics Logger (`MetricsLogger`)
`MetricsLogger` xuất đồng thời 2 tệp chuẩn hóa dòng **LF (`\n`)** cho mỗi đợt đánh giá kèm mã băm **SHA-256**:

1. **Tệp bảng CSV (19 cột cố định):**
   - *Định danh & chế độ:* `run_id`, `regime`, `feature_profile`, `n_features`, `task_mode`.
   - *Nguồn gốc & kiểm soát:* `origin`, `split`, `seed`, `is_mock_or_sample`, `sample_count`.
   - *Hiệu năng phân loại:* `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`.
   - *An toàn IDS & hội tụ:* `benign_fpr`, `attack_roc_auc`, `attack_average_precision`, `best_round`.
2. **Tệp báo cáo JSON có cấu trúc:**
   - Gắn `config_version`, `config_path`, `config_sha256`, `input_artifacts` (kèm `SHA-256` tệp `.npz`, `checkpoint_sha256`, `model_signature`), `comparison_csv_sha256`.
   - Lưu đầy đủ `comparability_envelope`, ma trận nhầm lẫn `5×5`, chỉ số chi tiết từng lớp (`precision`, `recall`, `fnr`, `f1`, `fpr_ovr`, `support`), kiểm tra độ phủ lớp `coverage`, nhật ký chọn checkpoint tốt nhất và thống kê độ trễ tách 3 lớp (`ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`).

### 3.2. Evaluate Script (`training/w04_a3/eval_cfg0_vs_cfga.py`)
Script triển khai 5 lớp bảo vệ chống sai lệch đánh giá:
1. **Nạp `.npz` an toàn (`allow_pickle=False`):** Xác minh đủ mảng `y_true`, `y_pred`, `y_prob`, hữu hạn 100%, nằm trong `[0, 1]`, tổng xác suất hàng hợp lệ và chuẩn hóa lại ở `float64` để loại trừ sai số làm tròn `float32`.
2. **Cổng đóng băng tập Kiểm thử:** Mọi đánh giá trên `split = "test"` bắt buộc `checkpoint_frozen = True`.
3. **Mở khóa `origin = "REAL"` có điều kiện:** Chỉ kích hoạt khi nạp từ cấu hình `v1.0-locked` có `origin_real_unlocked = True`.
4. **Kiểm định đối chứng công bằng (`are_runs_comparable`):** Tự động bật `require_comparable = True` khi cả `CFG-0` và `CFG-A` đều là `origin = "REAL"`, ép trùng khớp tuyệt đối `task_mode`, `class_order`, `origin`, `split`, `sample_count`, `sample_ids_sha256`, `y_true_sha256` và `split_manifest_sha256`.
5. **Trung thực dữ liệu giả lập:** Khi chưa có tệp `.npz` dự đoán FL thật từ B3/C2, dòng `CFG-A` mặc định được gắn rõ `origin = "SYNTHETIC"`, `is_mock_or_sample = True`, `cfg_a_mode = "MOCK_PLACEHOLDER_PENDING_B3_C2"` và `strictly_comparable = False` (`mismatch:origin`).

---

## 4. Định nghĩa Baseline Comparison (`CMP-01` → `CMP-04`)

### 4.1. Ma trận đối chứng chính thức Giai đoạn 2

| Mã | Baseline | Candidate | Mục tiêu đánh giá | Tiêu chí bắt buộc |
|---|---|---|---|---|
| **CMP-01** | `CFG-0` (Tập trung) | `CFG-A_IID` (`FedAvg`, `K=5`) | Đo khoảng cách hiệu năng giữa IDS tập trung và FL phân bố đồng nhất. | `strictly_comparable=True`, 3 seeds `[42, 43, 44]`. |
| **CMP-02** | `CFG-0` (Tập trung) | `CFG-A_NON_IID_ALPHA05` (`Dirichlet α=0.5`) | Định lượng mức đánh đổi `ΔMacro-F1` và `ΔBenign FPR` dưới Non-IID. | Phân hoạch `Train-only` (`0%` rò rỉ Test), `strictly_comparable=True`. |
| **CMP-03** | `b2_baseline_a_23` (có `can_id_int`) | `b2_baseline_b_22` (loại `can_id_int`) | Kiểm chứng mức phụ thuộc đường tắt `CAN ID` (Ablation Study). | Cùng mô hình, cùng tập Test khóa, đồng bộ `global_iat`. |
| **CMP-04** | `MLPBaseline` (`frame_2d`) | `1D-CNN / LSTM` (`sequence_3d`, W06) | Đánh giá lợi ích của mô hình chuỗi thời gian so với baseline khung đơn. | Cùng ngân sách mẫu, báo cáo `mean ± std` trên `[42, 43, 44]`. |

### 4.2. Quy ước Delta và Quy tắc quyết định
- `delta_<metric> = candidate - baseline`:
  - **Cải thiện khi `delta > 0`:** `macro_f1`, `weighted_f1`, `accuracy`, `attack_roc_auc`, `attack_average_precision`.
  - **Cải thiện khi `delta < 0`:** `benign_fpr`, `fnr` từng lớp tấn công, `ids_inference_ms`, `fl_communication_ms`.
- **Chọn checkpoint tối ưu:** `max(val macro_f1)` → hòa xét `min(val_loss)` → dừng sớm `early_stopping_patience = 5`.

---

## 5. Kết quả thực nghiệm & Kiểm chứng Tuần 4

### 5.1. Kết quả `CFG-0` thật trên tập HCRL 100k (`15,002` mẫu Kiểm thử)
Đầu vào: `results/w04_a2/real_hcrl_100k_test_predictions.npz` (`origin="REAL"`, `split="test"`, `checkpoint_frozen=True`, `seed=42`).

| Chỉ số tổng hợp | Giá trị `Phase2Evaluator` (`results/w04_a3/`) | Giá trị báo cáo của A2 | Đối khớp |
|---|---:|---:|---|
| **Accuracy** | `0.994067` | `0.994067` | Khớp 100% |
| **Macro-F1** | `0.972996` | `0.972996` | Khớp 100% |
| **Weighted-F1** | `0.994198` | `0.994198` | Khớp 100% |
| **Benign FPR** | `0.006560` | `0.006560` | Khớp 100% |
| **Attack ROC-AUC** | `0.999601` | *(bổ sung bởi A3)* | Hợp lệ |
| **Attack Average Precision (AP)** | `0.998145` | *(bổ sung bởi A3)* | Hợp lệ |
| **Độ trễ suy luận trung bình** | `0.0104 ms/mẫu` | `0.0104 ms/mẫu` | Khớp 100% |

### 5.2. Phân tích chi tiết từng lớp (`CFG-0` thật, `hcrl_multiclass_5`)

| Lớp (`class_id`) | Support | Precision | Recall | FNR (Bỏ sót) | F1-Score |
|---|---:|---:|---:|---:|---:|
| `normal (0)` | `12,347` | `0.999430` | `0.993440` | `0.006560` | `0.996426` |
| `dos (1)` | `606` | `1.000000` | `1.000000` | `0.000000` | `1.000000` |
| `fuzzy (2)` | `192` | `0.832579` | `0.958333` | `0.041667` | `0.891041` |
| `gear (3)` | `978` | `0.956012` | `1.000000` | `0.000000` | `0.977511` |
| `rpm (4)` | `879` | `1.000000` | `1.000000` | `0.000000` | `1.000000` |

*Nhận xét:* Lớp `fuzzy` có số mẫu ít nhất (`192` mẫu) và độ khó cao nhất (`Precision = 0.8326`, `FNR = 4.17%`), với `37` khung `normal` bị báo động giả sang `fuzzy` và `44` khung `normal` sang `gear` — đây là trọng tâm cần theo dõi khi chuyển sang `CFG-A Non-IID` ở Tuần 5–6.

### 5.3. Bảng đối chứng `CFG-0 vs CFG-A` (`results/w04_a3/cfg0_vs_cfga_metrics.csv`)

| Run ID | Regime | Origin | Mock? | Accuracy | Macro-F1 | Benign FPR | Attack ROC-AUC | Attack AP |
|---|---|---|---|---:|---:|---:|---:|---:|
| `CFG0_MLP_HCRL_FRAME_18_S42` | `CFG-0` | `REAL` | `False` | `0.994067` | `0.972996` | `0.006560` | `0.999601` | `0.998145` |
| `CFGA_FL_MOCK_HCRL_FRAME_18_S42` | `CFG-A_NON_IID_ALPHA05` | `SYNTHETIC` | `True` | `0.994067` | `0.972996` | `0.006560` | `0.997796` | `0.982180` |

*Lưu ý minh bạch:* Dòng `CFG-A` ở Tuần 4 là placeholder giả lập phục vụ kiểm thử đường ống xuất JSON/CSV và cổng `are_runs_comparable()` (`strictly_comparable = False`, lý do `mismatch:origin`). Khi B3/C2 bàn giao tệp dự đoán FL thật ở Tuần 5, chỉ cần chạy lại lệnh với cờ `--cfg-a-npz <file> --cfg-a-real` để tự động khóa đối chứng thật.

---

## 6. Bằng chứng Kiểm thử & Toàn vẹn Artifact

### 6.1. Kết quả chạy kiểm thử tự động (`results/w04_a3/test_results.txt`)
- `python -B -m unittest discover -s tests/w03_a3 -v`: **41/41 tests PASSED** (`0.047s`)
- `python -B -m unittest discover -s tests/w04_a3 -v`: **6/6 tests PASSED** (`0.310s`)
  - Kiểm định tải cấu hình `v1.0-locked` và từ chối cấu hình chưa khóa / còn `pending_decisions`.
  - Kiểm định khớp số liệu `CFG-0` thật 100% với A2, chuẩn dòng LF, khớp `SHA-256` và gắn cờ trung thực cho `CFG-A` mock.
  - Kiểm định cặp `REAL` vs `REAL` đạt `strictly_comparable = True` và bắt lỗi ngay khi lệch `split_manifest_sha256`.
  - Kiểm định từ chối mảng xác suất chứa `NaN`.

### 6.2. Danh mục tệp bàn giao & mã băm SHA-256 (`results/w04_a3/`)
- `configs/w04_a3/experiment_config.json` — Cấu hình thực nghiệm khóa `v1.0-locked`
- `training/w04_a3/locked_config_loader.py` — Bộ kiểm định cấu hình khóa
- `training/w04_a3/eval_cfg0_vs_cfga.py` — Evaluate script nối `Phase2Evaluator` với `CFG-0` & `CFG-A`
- `docs/w04_a3/baseline_comparison_spec.md` — Đặc tả kỹ thuật chi tiết
- `results/w04_a3/cfg0_real_hcrl_100k_report.json` & `cfg0_real_hcrl_100k_metrics.csv`
- `results/w04_a3/cfg0_vs_cfga_eval_report.json` & `cfg0_vs_cfga_metrics.csv`
- `results/w04_a3/SHA256SUMS.txt` & `results/w04_a3/test_results.txt`
- `README_W04_A3.md` — Hướng dẫn tái lập nhanh

