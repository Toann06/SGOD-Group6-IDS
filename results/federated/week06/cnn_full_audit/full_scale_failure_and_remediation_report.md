# Full-Scale CNN Failure Analysis & Remediation Feasibility Study (W06-B2)

- **Task:** `SGOD-P2-W06-B2` (`REQ-05`) | **PR:** `#50`
- **CNN Upstream Reference:** `aaf4ba10384a59857b82894067fb30cb34245bef` (`PR #61`)
- **Evidence JSONs:**
  - [iid_K5_seed42_s42_audit_and_runtime.json](./iid_K5_seed42_s42_audit_and_runtime.json)
  - [remediation_study_balanced_5class.json](./remediation_study_balanced_5class.json)

## 1. Tóm tắt sự cố trên Full-Scale Run đầu tiên (`iid_K5_seed42`, seed `42`)
- Chạy thành công về mặt hạ tầng (`EXIT=0`, `30/30` client updates `accepted=1`, `9,777,415` mẫu/round, `wall=2375.27s` / `39.59 phút`, `~371.6s/round`, peak system RAM delta `~3.38 GiB`, steady `~2.07 GiB`).
- Tuy nhiên `val_macro_f1` trên `full global/val` (`1,912,480` dòng) sụp giảm nghiêm trọng ngay từ round 1:
  - Round `0` (checkpoint A2 gốc): `val_macro_f1 = 0.991817`, `val_fpr = 0.001855`, `val_loss = 0.177706`
  - Round `1` (`best_round`): `val_macro_f1 = 0.656932`, `val_fpr = 0.159115`, `val_loss = 0.535923`
  - Round `6` (early stopping): `val_macro_f1 = 0.582366`, `val_fpr = 0.255463`, `val_loss = 0.780656` (`val_f1_fuzzy = 0.078140`)

## 2. Nguyên nhân gốc đã kiểm chứng định lượng
- **Phân mảnh cấp dòng từ B1 vs chuỗi liên tục:** `build_causal_23_and_22_with_segments(max_line_gap=1)` reset toàn bộ 5 đặc trưng thời gian và `segment_id` khi đứt `source_line`:
  - `iid_K5_seed42/client_0`: `avg_seg_len = 1.25` (`80.06%` cửa sổ dài `1` frame, `0.0%` đủ `16` frames; `scaled_freq_1s_mean = -3.2148`).
  - `label_K5_a0.5_nsiid_seed42/client_0`: `avg_seg_len = 1.33`; `label_K5_a0.5_seed42/client_0`: `avg_seg_len = 1.14`.
  - `full global/val`: `avg_seg_len = 50,000+` (`99.96%` đủ `16` frames trên tập đối chứng `200k` liên tục).
  - *(Trên bản `scaled` trước đó, `scaled global/val` cũng bị cắt thành `avg_seg_len = 4.03`, vô tình che khuất xung đột này.)*
- **Loại trừ các giả thuyết khác:** Round 0 đạt `0.991817` (loại trừ checkpoint init & scaler); thử **1 client đơn lẻ không FedAvg** trên lát cắt `50k` đủ 5 lớp làm `val_macro_f1` sụt `0.9935 → 0.8713` (loại trừ FedAvg).

## 3. So sánh các phương án khắc phục cô lập (5 lớp cân bằng, `250k` train / `200k` contiguous `val`, 3 rounds)
| Phương án | Round 0 | Round 1 | Round 2 | Round 3 | `val_loss` (r3) | `val_fpr` (r3) | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`row_iid` + CNN 23f) | `0.9935` | `0.9523` | `0.9295` | `0.9162` | `0.1162` | `0.0339` | Sụp giảm liên tục (**FAIL**) |
| Option 6 (`row_iid` + MLP 23f `frame_2d`) | `0.9527` | `0.9474` | `0.9461` | `0.9532` | `0.0784` | `0.0189` | Ổn định, nhưng đổi model demo |
| Option 5 (`time_K5_seed42` + CNN 23f) | `0.9935` | `0.9903` | `0.9931` | `0.9867` | `0.0155` | `0.0046` | Tốt, nhưng thiếu IID & Dirichlet |
| Option 3 (`block=200 IID` + CNN 23f) | `0.9935` | `0.9786` | `0.9727` | `0.9687` | `0.0266` | `0.0047` | Khá hơn, `fuzzy` tụt (`0.8722`) |
| **Option 4 (`pre-partition causal windows` + `row_iid` + CNN 23f)** | `0.9935` | `0.9915` | **`0.9938`** (`loss=0.0095`) | **`0.9901`** | **`0.0124`** | **`0.0034`** | **Tối ưu nhất**, vượt Round 0 ở r2 |

## 4. Giới hạn & Hệ quả ngữ cảnh lịch sử liên client (Option 4)
- **Ưu điểm:** Bảo toàn 100% membership từng dòng B1 (`n_k`, phân bố 5 lớp), giữ nguyên `CANConv1DNet 23f`, **zero val/test leakage**, **zero future leakage** (chỉ dùng `[max(seg_start, idx-15)..idx]`), và giảm raw RAM từ `~3.51–3.79 GiB` xuống **`~1.21 GiB`**.
- **Hệ quả cần nhóm phê duyệt:** Trong ngữ cảnh bus CAN dùng chung, 15 frame quá khứ của một mẫu gán cho `client_k` được trích trên luồng `TRAIN` liên tục (có thể chứa frame thuộc client khác về mặt chỉ mục dòng). Nếu yêu cầu cách ly lịch sử tuyệt đối theo từng client thì phải dùng Option 3 (B1 chia lại block partition), Option 5 (`time_K5_seed42`), hoặc Option 6 (`MLP 23f`).
