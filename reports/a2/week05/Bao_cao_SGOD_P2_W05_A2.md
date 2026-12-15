# BÁO CÁO KỸ THUẬT: HUẤN LUYỆN THẬT `MLPBaseline` 3 HẠT GIỐNG VÀ ĐỐI CHỨNG `ABLATION CAN ID` (`23f` SO VỚI `22f`) — SGOD-P2-W05-A2

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Tên đề tài chính thức** | Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán *(SGOD FL-BC-IDS)* |
| **Đơn vị & Nhóm thực hiện** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6 |
| **Mã nhiệm vụ & Giai đoạn** | `SGOD-P2-W05-A2` · Giai đoạn 2 – Tuần 5 (`14/12/2026 – 20/12/2026`, hạn bàn giao `17/12/2026`) |
| **Nội dung / Phạm vi** | Huấn luyện thật `MLPBaseline` (`CFG-0`) qua `3` hạt giống `[42, 43, 44]` cho cặp đối chứng `b2_baseline_a_23` (`23f`) và `b2_baseline_b_22` (`22f`, loại bỏ cột `can_id_int` trực tiếp), đồng bộ quy tắc đặc trưng thời gian với `B2`, khóa checkpoint trước khi chấm Test và kiểm định tương thích `C2`/`C3`/`A3`/`A4` |
| **Tác giả** | **Trương Trọng Tấn** *(Vị trí A2 – Kỹ sư Mô hình AI/IDS)* |

---

## 1. Mục tiêu và Thiết kế Thí nghiệm (`P2-W5-A2`)

Nhiệm vụ `P2-W5-A2` chuyển từ nguyên mẫu khung đơn `hcrl_frame_18` (`18f`, Tuần 4) sang cặp hồ sơ đối chứng có đặc trưng thời gian nhân quả theo đúng `docs/model_interface.md (v1.0.2)` và `P1-W3-B2/docs/preprocessing/feature_extraction_spec_v1.md`:

1. **`b2_baseline_a_23` (`23f`):** Gồm `18` cột gốc của `hcrl_frame_18` (`can_id_int`, `dlc`, `data_0..7`, `payload_mask_0..7`) kết hợp `5` đặc trưng thời gian nhân quả: `inter_arrival_time`, `global_iat`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`.
2. **`b2_baseline_b_22` (`22f` – Ablation cột `CAN ID` trực tiếp):** Loại bỏ hoàn toàn cột `can_id_int` trực tiếp khỏi `b2_baseline_a_23` *(lưu ý: các đặc trưng thời gian theo nhóm ID vẫn giữ theo đặc tả `B2`)*.
3. **Kỷ luật chống rò rỉ dữ liệu & đồng bộ đặc tả `B2`:**
   - Bắt buộc `timestamp` hữu hạn và đơn điệu không giảm trong từng `source_file`; đặt lại trạng thái thời gian tại mọi ranh giới `source_file` và khi khoảng ngắt **`gap > 1,0s`**; cửa sổ tần suất nửa mở `(cur_ts − 1,0s, cur_ts]`; `rolling_mean_iat`/`rolling_std_iat` (`ddof = 1`) chỉ tính trên các `IAT` đã xác định.
   - Chặn tuyệt đối trùng lặp định danh `(source_file, source_line)` trong từng tập và giữa `Train` (`70.923`), `Val` (`12.011`), `Test` (`15.002`); bắt buộc đủ `4` tệp manifest nguồn gốc trước khi gắn nhãn `training_origin = "REAL"`.
   - `StandardScaler` (`train_only_standard_scaler`) chỉ khớp trên tập `train` và lưu `mean`/`std` đã kiểm định trong `.meta.json`.
   - Chọn checkpoint tốt nhất thuần trên tập `val` theo **`max val Macro-F1`** (hòa xét **`min val_loss`** với loss có trọng số bất biến theo `batch_size`), **khóa `checkpoint_frozen = True` và xác thực `verify_checkpoint(..., require_frozen=True, verify_sha256=True)` trước khi chấm tập `test`**.

---

## 2. Kết quả Huấn luyện Thật qua 3 Hạt giống (`[42, 43, 44]`)

### 2.1. Bảng tổng hợp `mean ± std` trên `15.002` mẫu Kiểm thử HCRL thật

| Hồ sơ đặc trưng | Chiều `F` | Best Seed (`Val`) | `Test Accuracy` | `Test Macro-F1` | `Test Weighted-F1` | `Benign FPR` | `Fuzzy Recall` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`b2_baseline_a_23`** *(có `can_id_int`)* | `23` | `42` | `0.9873 ± 0.0015` | **`0.9451 ± 0.0068`** | `0.9881 ± 0.0013` | `0.0154 ± 0.0019` | **`1.0000 ± 0.0000`** |
| **`b2_baseline_b_22`** *(bỏ cột `can_id_int`)* | `22` | `44` | **`0.9877 ± 0.0008`** | `0.9450 ± 0.0063` | **`0.9883 ± 0.0006`** | **`0.0115 ± 0.0025`** | `0.9931 ± 0.0025` |
| **Chênh lệch `23f − 22f` (`Ablation`)** | `+1` | — | `-0.0004` | `+0.0001` | `-0.0003` | `+0.0039` | `+0.0069` |

### 2.2. Chi tiết từng lượt chạy (`6` lượt chạy thật, `5` epoch/lượt, lưu đủ `val_history` trong JSON)

| Hồ sơ | Seed | Best Epoch | `Val Macro-F1` | `Val Loss` | `Test Acc` | `Test Macro-F1` | `Benign FPR` | `Fuzzy Recall` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b2_baseline_a_23` | `42` *(Best)* | `4` | `0.9898` | `0.0256` | `0.9895` | `0.9546` | `0.0128` | `1.0000` |
| `b2_baseline_a_23` | `43` | `5` | `0.9790` | `0.0147` | `0.9863` | `0.9399` | `0.0166` | `1.0000` |
| `b2_baseline_a_23` | `44` | `4` | `0.9773` | `0.0234` | `0.9861` | `0.9407` | `0.0168` | `1.0000` |
| `b2_baseline_b_22` | `42` | `5` | `0.9662` | `0.0331` | `0.9876` | `0.9417` | `0.0134` | `0.9948` |
| `b2_baseline_b_22` | `43` | `5` | `0.9740` | `0.0353` | `0.9867` | `0.9395` | `0.0131` | `0.9896` |
| `b2_baseline_b_22` | `44` *(Best)* | `5` | `0.9776` | `0.0493` | `0.9887` | `0.9538` | `0.0080` | `0.9948` |

### 2.3. Nhận xét khoa học rút ra từ thí nghiệm `Ablation cột CAN ID trực tiếp`
1. **Cải thiện rõ rệt trên lớp hiếm `Fuzzy`:** Bổ sung `5` đặc trưng thời gian nhân quả theo đặc tả `B2` nâng **`Fuzzy Recall` từ `95,83%` (Tuần 4 `18f`) lên `100,00%`** trên cả `3/3` seed của `23f` và **`99,31% ± 0,25%`** trên `22f`.
2. **Tác động của việc loại bỏ cột `can_id_int` trực tiếp:** Hiệu năng `Test Macro-F1` trung bình gần như tương đương (`0,9451` so với `0,9450`), trong khi `22f` giảm `Benign FPR` từ `1,54%` xuống `1,15%`. Kết quả cho thấy việc loại bỏ cột `can_id_int` trực tiếp không làm suy giảm khả năng phát hiện khi các đặc trưng thời gian theo nhóm ID và payload được giữ lại.

---

## 3. Kiểm định Chất lượng & Tương thích Liên nhóm (`C2`, `C3`, `A3`, `A4`, `B2/B3`)

| Cổng kiểm tra | Trạng thái | Chi tiết xác minh |
|---|---|---|
| Kiểm kiểu & Lint (`pyrefly` + `ruff`) | **ĐẠT** | `pyrefly 0 errors` · `ruff All checks passed` (đạt cả `--target-version py310`) |
| Kiểm thử tự động (`pytest`) | **ĐẠT** | `16/16 PASSED` (phủ đủ timestamp đi lùi/NaN/Inf, biên `1,0s`, reset `gap > 1,0s`, chặn trùng split, chặn thiếu manifest, chặn metadata sai kiểu, loss bất biến theo `batch_size`, cầu nối `B2/B3` & `C3→C2`) |
| Tương thích `W4-A2` / `W4-C2` (`FLServer`) | **ĐẠT** | Cả `2` checkpoint `23f` & `22f` vượt qua `w04_a2.verify_checkpoint()` (`sha_match=True`, `sig_match=True`) |
| Đường truyền `W4-C3 → W4-C2` (`G4`) | **ĐẠT (qua cầu nối)** | `C3` giải mã theo thứ tự khóa từ điển trong khi `C2` yêu cầu thứ tự đăng ký PyTorch; khi gọi `reorder_state_dict_for_model()` ở điểm giải mã, cả `2/2` checkpoint `23f` & `22f` hoàn tất trọn vòng `encode_client_update → decode_client_update → FLServer.submit_update → finalize_round (status="completed")` |
| Tương thích `W4-A3` & `W4-A4` | **ĐẠT** | Đủ `6/6` tệp `.npz` chứa sẵn `sample_ids` (`source_file:source_line`) cho `require_comparable=True`, vượt qua `A4 reliability()` |
| Tương thích Python `3.10.11` (`W5-B2`) | **Đạt kiểm tra tĩnh** | `7/7` tệp `w05_a2` dùng `timezone.utc`, đạt phân tích cú pháp Python `3.10` & `ruff --target-version py310` *(chưa chạy trực tiếp trên môi trường Python `3.10.11` + PyTorch `2.6` của `B2`; lưu ý `w04_a2` gốc vẫn dùng `datetime.UTC`)* |

---

## 4. Ghi chú Tích hợp cho `B2/B3`, `C2/C3` và Giới hạn Trung thực

1. **Cầu nối `B2/B3` (`18f → 23f/22f`):** `LocalClientDataset` của `W5-B2` hiện xuất tensor `hcrl_frame_18` (`18f`). Để chạy `B3` với checkpoint `23f`/`22f` của `W5-A2`, sử dụng trực tiếp hàm `transform_18f_stream_to_profile(x_18, timestamps, source_files, feature_profile, meta["scaler_stats"])` trong `models/w05_a2/feature_profiles.py` (hoặc dùng checkpoint `18f` của `W4-A2` nếu giữ nguyên `18f`).
2. **Thống nhất thứ tự khóa `C3 → C2`:** Đề nghị `C3` (`src/fl/transport.py`) hoặc `C2` (`src/fl/validation.py`) chuẩn hóa thứ tự khóa `state_dict` khi giải mã `G4` (hoặc tái sử dụng `reorder_state_dict_for_model()` của `w05_a2`) trước mốc tích hợp `19/12`.
3. **Phạm vi dữ liệu:** Thực nghiệm chạy trên lát cắt `100.000` dòng HCRL liên tục vật lý (`purged_temporal_split`, `15.002` mẫu Kiểm thử); mở rộng toàn bộ tập dữ liệu và kiến trúc chuỗi `1D-CNN/LSTM` thực hiện ở Tuần 6 (`P2-W6-A2`).
