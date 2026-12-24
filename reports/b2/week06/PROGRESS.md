# W06-B2 Progress & Session Summary

- **Task:** SGOD-P2-W06-B2 (`REQ-05`)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (pushed `e770883`, PR `#50` Open/Ready for review; cập nhật checkpoint cục bộ chưa stage/commit/push)
- **CNN Upstream Commit:** `aaf4ba10384a59857b82894067fb30cb34245bef` (PR `#61`, Draft/Open)
- **Latest observed `origin/main`:** `b4beb12` (PR `#47`)

## Đã hoàn thành (24/12/2026)
1. **12/12 CNN Scaled Runs + đầy đủ A3 Metrics v1 trên `global/val` (`SCALED`, validation-only):** đã commit & push (`3fb9ab5`, `e770883`).
2. **Dữ liệu full-scale `label_K5_a0.5_seed42.zip`:** **`15/15` SHA-256 exact match**, `9,777,415` dòng, `0` lỗi metadata/nhãn/`source_line`/timestamp; **5/5 junctions** `week06_full_export_root` đã verify (`GLOBAL_TEST_OMITTED=True`).
3. **Lượt chạy full-scale đầu tiên `iid_K5_seed42`, seed 42 — HOÀN TẤT `EXIT=0` (early stopping round 6, `smoke=false`, `mock=0`):**
   - Precheck RAM: `7.80 GiB / 15.21 GiB (48% load)`, `pf_avail=17.85 GiB` (đạt cả ngưỡng chuẩn lẫn ngoại lệ 1 lần `>=5.50 GiB`).
   - Output: `D:\SGOD\SGOD-B2\outputs\week06_cnn_full\runs\iid_K5_seed42_s42\`, audit JSON: `D:\SGOD\SGOD-B2\outputs\week06_cnn_full\iid_K5_seed42_s42_audit_and_runtime.json`.
   - `30/30` client updates `accepted=1` (`9,777,415` mẫu/round, `c3_payload_bytes=104340`, `7/7` unique `global_model_hash`, `7` file `confusion/`).
   - **Thời gian & RAM thực tế:**
     - Tổng wall time: **`2375.27s` (`39.59 min`)**; `round_seconds` logged (trước `log_global()`): **`343.58s`**; cộng `~28s` eval `global/val` → **`~371.6s/round` (`6.19 min/round`)**, nhanh hơn **13.5%** so với ước tính `429.7s/round`.
     - System RAM delta: **peak `~3.38 GiB`** (`7.80 → 4.42 GiB` min), **steady `~2.07 GiB`** (`5.73 GiB` median). *(Lưu ý: `proc.ws_mib=4.3 MiB` chỉ là PID stub launcher của `.venv\Scripts\python.exe`.)*
     - Ước tính lại 8 runs còn lại: **`5.31h` (6r) | `8.62h` (10r) | `41.66h` (50r)**.

### PHÁT HIỆN NGHIÊM TRỌNG — Sụt giảm `val_macro_f1` do xung đột phân mảnh chuỗi với partition cấp dòng B1
| Round | `val_macro_f1` | `val_attack_recall` | `val_fpr` | `val_f1_fuzzy` | `val_loss` | `round_s` (fit+FedAvg) |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | **`0.991817`** | `0.994888` | `0.001855` | `0.974331` | `0.177706` | `0.0` |
| `1` (best FL) | **`0.656932`** | `0.878390` | `0.159115` | `0.199141` | `0.535923` | `345.29` |
| `2` | `0.607676` | `0.876298` | `0.225756` | `0.139614` | `0.787620` | `341.24` |
| `3` | `0.589790` | `0.874814` | `0.254822` | `0.114864` | `0.827666` | `337.28` |
| `4` | `0.589722` | `0.871509` | `0.251064` | `0.099432` | `0.812141` | `340.21` |
| `5` | `0.583529` | `0.869759` | `0.251472` | `0.088593` | `0.788455` | `343.39` |
| `6` (early stop) | **`0.582366`** | `0.867218` | `0.255463` | `0.078140` | `0.780656` | `354.07` |

**Bằng chứng phân mảnh (`50,000` dòng đầu mỗi file):**
- `full_iid_client0`: `40,030` line breaks → **`avg_seg_len = 1.25`**
- `full_nsiid_client0`: `37,487` line breaks → **`avg_seg_len = 1.33`**
- `full_pure_dirichlet_client0`: `43,674` line breaks → **`avg_seg_len = 1.14`**
- `full_time_client0`: `0` line breaks → **`avg_seg_len = 50,000.0`**
- `full_global_val`: `0` line breaks → **`avg_seg_len = 50,000.0`**
- `scaled_global_val`: `12,400` line breaks → **`avg_seg_len = 4.03`** (vô tình che lỗi này trên bản `scaled`!)

**KHÔNG chạy 8 runs full-scale còn lại** cho tới khi nhóm thống nhất hướng xử lý. `--final-test` vẫn **LOCKED**.

4. **Hoàn tất điều tra nguyên nhân gốc & nghiên cứu khả thi khắc phục cô lập (25/12/2026):**
   - Kiểm tra 7 nhánh upstream (`origin/main`, `PR #61`, `W06-A2`, `W06-A3`, `W06-B1`, `W07-B1`, `W07-A2`): **không có** bản sửa sẵn cho xung đột phân mảnh này (`W07-B1` dùng MLP `frame_2d`).
   - Xác minh định lượng Phase 2 (`iid_client0_50k`): `avg_seg_len=1.25`, **`80.06%`** cửa sổ chỉ dài `1` frame, **`0.0%`** đủ `16` frames; 1 client đơn lẻ (không FedAvg) đủ làm `val_macro_f1` sụt `0.9935 → 0.8713` → loại trừ FedAvg, scaler, checkpoint init.
   - Thực nghiệm đối chứng 5 lớp cân bằng (`250k` train / `200k` contiguous val, 3 rounds, `remediation_study_balanced_5class.json`):
     - Baseline `row_iid + CNN`: `0.9935 → 0.9162` (`fpr=0.0339`) — **FAIL**.
     - Option 6 (`row_iid + MLP 23f`): `0.9527 → 0.9532` (`fpr=0.0189`) — ổn định nhưng đổi model.
     - Option 5 (`time_K5_seed42 + CNN`): `0.9935 → 0.9931 (r2) → 0.9867 (r3)` — tốt nhưng không có IID/Dirichlet.
     - Option 3 (`block=200 IID + CNN`): `0.9935 → 0.9687` (`fuzzy` giảm còn `0.8722`).
     - **Option 4 (`pre-partition causal windows trên TRAIN liên tục + row_iid slicing + CNN`):** **`0.9935 → 0.9938 (r2, loss=0.0095, fpr=0.0021) → 0.9901 (r3)`** — **tốt nhất**, bảo toàn 100% membership B1 & model CNN 23f, chỉ tiêu tốn **`~1.21 GiB`** raw RAM; nhưng cần phê duyệt của A1/A2/Leader vì dùng lịch sử 15 frame trước trong shared TRAIN bus & sửa runner.
