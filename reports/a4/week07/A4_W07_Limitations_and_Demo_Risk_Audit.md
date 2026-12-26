# BÁO CÁO GIỚI HẠN HỆ THỐNG CUỐI GIAI ĐOẠN 2 & KIỂM THỬ RỦI RO DEMO (`SGOD-P2-W07-A4`)

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Dự án** | Xây dựng hệ thống phát hiện xâm nhập bằng Học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán (`SGOD FL-BC-IDS`) |
| **Đơn vị & Nhóm** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Khoa CNTT — Nhóm 6 |
| **Mã nhiệm vụ & ClickUp ID** | `SGOD-P2-W07-A4` (`z8tj1hzwfu`) — Giai đoạn 2, Tuần 7 (`25/12/2026 – 27/12/2026`) |
| **Phụ trách** | **A4 — Huỳnh Lê Yến Nhi** (`@huynhleyennhi05`, QA / Analysis & Testing) |
| **Nhánh Git chuẩn** | `feature/P2-W07-A4-demo-risk-audit` (tạo từ `origin/main` `23dbf50`) |
| **Nguồn đối chiếu chính thức** | `main` (`W04–W06`, `W06-B3 #59`, `W06-C2 #62`, `W06-C1 #64`), `PR #60` (`W07-A2` Demo Model Release), `PR #61` (`W06-C3` / CNN trên FLServer), `PR #65` (`W07-C2`), `PR #50` (Phân mảnh chuỗi 1D-CNN), `PR #53` (`W07-B1` manifest) |

---

## 1. Xác minh Bản Phát hành Đóng băng Demo (`W07-A2` — PR #60)

Script kiểm định `scripts/w07_a4/demo_risk_guard.py` đã xác minh **100% khớp mật mã (`checkpoint_sha256`, `state_dict_sha256`, `checkpoint_frozen = True`, container zip hợp lệ, `feature_order` chuẩn)** trên toàn bộ 3 mô hình trong `results/w07_a2/w07_a2_demo_release_manifest.json`:

| Mô hình | Vai trò Demo | Kiến trúc & Chế độ | Tham số / Wire Size | Độ trễ (`batch=256`) | `T_opt` (Val ECE-10) | Trạng thái kiểm định |
|---|---|---|---:|---:|---:|---|
| **`cnn1d_23f`** | `PRIMARY_DEMO_CANDIDATE` | `cnn1d_seq v2.0.0`, `sequence_3d (L=16)` | `25.797` / `101.89 KiB` | `0.00859 ms/khung` | `0.35` *(Val NLL; Demo freeze giữ `T = 0.40` đồng bộ A1/A2/A3)* | **VERIFIED (100%)** |
| **`cnn1d_22f`** | `ABLATION_DEMO_CANDIDATE` | `cnn1d_seq v2.0.0`, `sequence_3d (L=16)` | `25.605` / `101.14 KiB` | `0.00910 ms/khung` | `0.37` *(Val NLL; Demo freeze giữ `T = 0.40` đồng bộ A1/A2/A3)* | **VERIFIED (100%)** |
| **`mlp_23f`** | `FALLBACK_BASELINE` | `mlp_baseline v1.0.0`, `frame_2d` | `12.037` / `47.85 KiB` | `0.00114 ms/khung` | *(W05 baseline)* | **VERIFIED (100%)** |

---

## 2. Giới hạn Hệ thống Cuối Giai đoạn 2 (8 Giới hạn Cốt lõi)

### 2.1. Hai tình huống lỗi thực tế trọng yếu ảnh hưởng trực tiếp tới Demo

1. **`LIM-DEMO-01` — Phân mảnh chuỗi `1D-CNN` khi chia IID theo từng dòng (`PR #50` của Huy):**
   - **Hiện tượng (`observed`):** Khi chia dữ liệu `Train` theo kiểu **IID ngẫu nhiên từng dòng** cho `K = 5` Client, chỉ số vật lý `source_line` bị ngắt quãng liên tục, khiến **`~80%` cửa sổ nhân quả `L = 16` bị reset xuống chỉ còn `1` khung thực** (mô phỏng độc lập trong `demo_risk_guard.py` xác nhận tỷ lệ reset đạt `>75%` với IID theo dòng so với `<1%` khi chia khối liên tục). Hậu quả thực nghiệm trên `1D-CNN`: **`Macro-F1` tụt mạnh từ `99.18%` xuống `58.24%`**.
   - **Biện pháp khắc phục & giới hạn đi kèm:** Phải **dựng cửa sổ nhân quả trước khi chia Client** *(ghi rõ giới hạn: các khung quá khứ trong cửa sổ ở ranh giới có thể chồng lấn giữa các Client trong tập `Train`, tuyệt đối vẫn giữ `0%` rò rỉ với tập `Val/Test`)* **hoặc chia theo block thời gian liên tục**.

2. **`LIM-DEMO-02` — Rủi ro lệch cấu hình Manifest `#53` vs `#61` & Tràn RAM (OOM) trên Windows:**
   - **Lệch `SHA-256` manifest (`#53` vs `#61`):** Khi `PR #61` chuyển mặc định trên `FLServer` từ `MLP (v1.0.0, 47.85 KiB)` sang `1D-CNN (v2.0.0, 101.89 KiB)`, nếu dùng nhầm manifest/checkpoint cũ của `#53` sẽ phát sinh ngay lỗi lệch `model_id`, `model_version`, `checkpoint_sha256` và `state_dict_sha256`. Hàm `verify_frozen_checkpoint_for_demo(..., manifest_entry=...)` trong `w07_a4` đã kiểm thử bắt chặn `100%` sai lệch này trước khi khởi chạy Demo.
   - **Nguy cơ tràn RAM (OOM) trên Windows:** Vật chất hóa trực tiếp (*eager materialization*) toàn bộ tensor 3D `(N, L=16, D=23)` ở `float32` làm bộ nhớ phình **`16×`** so với bảng 2D:
     - Lát cắt `100k` (`70.923` dòng Train): `99.56 MiB` (`70.923 × 16 × 23 × 4 / 1024²`, an toàn).
     - Quy mô `1.000.000` dòng: `~1.403.81 MiB` (`~1.37 GiB`).
     - Toàn tập HCRL `13.990.000` dòng: **`~19.639.28 MiB` (`~19.18 GiB`)** — gây tràn RAM (OOM) ngay trên máy Windows `8–16 GB RAM`.
   - **Biện pháp bắt buộc:** Sử dụng `CausalSequenceDataset` dạng **lazy indexing** (chỉ giữ mảng 2D gốc và cắt cửa sổ `L = 16` theo từng batch), giảm tiêu thụ RAM `16×`.

### 2.2. Sáu giới hạn kỹ thuật & dữ liệu đã xác định xuyên suốt Giai đoạn 2

| Mã | Nhóm giới hạn | Bằng chứng định lượng (`observed` / `synthetic`) | Biện pháp / Định hướng |
|---|---|---|---|
| **LIM-03** | **Dữ liệu đơn xe (Single-Vehicle HCRL)** | `HCRL Car-Hacking` chỉ thu thập từ `1` xe; phân vùng FL `K = 3..5` là mô phỏng `Train-only` sau `Purged Temporal Split`. | Duy trì `can-train-and-test (CC BY 4.0)` làm phương án dự phòng; công bố rõ giả định đơn xe. |
| **LIM-04** | **Độ nhạy khi giả mạo `CAN ID` 5% (`PR #60` stress test)** | Kịch bản `can_id_spoof_11bit_5pct` (`750` khung Test): `cnn1d_23f` tụt `Macro-F1` `0.9794 → 0.8928` (`high_conf_errors` tăng `55 → 296`); **`cnn1d_22f` cũng tụt `0.9736 → 0.8996`** (chứng minh `22f` chỉ bỏ trực tiếp `can_id_int`, không hoàn toàn độc lập `CAN ID` do tương quan gián tiếp từ `can_id_freq_1s` / IAT). | Báo cáo trung thực cả 2 cấu hình `23f` & `22f`; kết hợp giám sát chuỗi và phòng thủ GĐ3. |
| **LIM-05** | **Khoảng cách `DoS FNR` trên `22f` (`W06-A4`)** | `cnn1d_22f` giảm `DoS FNR` 5× so với `mlp_22f` (`6.82% → 1.38%`), nhưng vẫn cao gấp `12.5×` so với `cnn1d_23f` (`0.11%`). | Dùng `cnn1d_23f` làm mô hình trình diễn chính, giữ `cnn1d_22f` làm cặp đối chứng ablation. |
| **LIM-06** | **Lỗi biên cố hữu `normal / fuzzy` (`W06-A4`)** | `17` mẫu (`23f`) và `10` mẫu (`22f`) bị sai đồng thời trên cả `MLP`, `1D-CNN` và `LSTM` do giao thoa nội tại của dữ liệu. | Ghi nhận trần dữ liệu; tổng hợp cảnh báo theo đa cửa sổ ở tầng ứng dụng. |
| **LIM-07** | **Nhạy với `IAT 10x` trên 5% khung (`PR #60`)** | `iat_burst_10x_5pct` giữ `Macro-F1` khá ổn (`0.9795` ở `cnn1d_23f`, `0.9701` ở `cnn1d_22f`), nhưng `DoS FNR` tăng nhẹ (`0.0% → 0.66%` ở `23f`, `1.49% → 1.82%` ở `22f`). | Tiếp tục theo dõi độ lệch phân phối thời gian khi chạy thực tế nhiều Client. |
| **LIM-08** | **Phạm vi bảo mật GĐ2 (chưa nối Blockchain thật)** | GĐ2 hoàn tất tuần tự hóa xác định `sgod-torch-bin-v1` và khớp `SHA-256` off-chain (`PASS` trên cả 3 model); Smart Contract & Lọc Lớp 2 triển khai ở GĐ3 (`W08–W10`). | Đã khóa đặc tả 12 kịch bản tấn công & ma trận 3 lớp tại `SGOD-P3-W08-A4` (`PR #54`). |

---

## 3. Kết quả Bộ Kiểm thử Lỗi có thể làm gãy Demo (`tests/w07_a4/`)

Bộ kiểm thử tự động `tests/w07_a4/test_w07_a4_demo_risks.py` chạy xanh **100% (`7/7` tests PASSED)** từ gốc kho, kiểm định toàn bộ **12 tình huống lỗi đầu vào + 5 tình huống lỗi checkpoint/manifest + 2 tình huống thực tế `#50` & OOM**:

| Nhóm lỗi gây gãy Demo | Kịch bản kiểm thử | Kết quả |
|---|---|---|
| **Đầu vào rỗng** | `empty_batch_2d` `(0, 23)`, `empty_batch_3d` `(0, 16, 23)`, `empty_window_3d` `(3, 0, 23)` | **REJECTED (100%)** |
| **Giá trị `NaN / Inf`** | `NaN` trong 2D, `+Inf` trong cửa sổ 3D | **REJECTED (100%)** |
| **Sai số chiều / kiểu dữ liệu** | Truyền `22` cột cho `23f`, truyền mảng 2D cho `sequence_3d`, `float64` thay vì `float32` | **REJECTED (100%)** |
| **Sai thứ tự cột / lệch schema** | Hoán đổi `can_id_int ↔ dlc`; cột cũ `payload_changed_bytes` thay vì `global_iat` | **REJECTED (100%)** |
| **Checkpoint hỏng / chưa freeze / lệch `#53` vs `#61`** | `checkpoint_frozen=False`, lệch `MLP` manifest vs `CNN` checkpoint, sửa `1 byte` `.pt`, file `BadZipFile`, thiếu `.pt` | **REJECTED (100%)** |
| **Vi phạm giao thức CAN** | `DLC = 9` (ngoài `[0..8]`), `can_id_int = 2048` (ngoài `[0..2047]`) | **REJECTED (100%)** |
| **Phân mảnh `#50` & OOM Windows** | Kiểm định tỷ lệ reset cửa sổ IID (`>75%` vs `<1%` block) & ngưỡng RAM eager 3D `>16 GiB` trên `13.99M` dòng | **VERIFIED (100%)** |

---

## 4. Checklist Ứng phó Rủi ro trước Giờ Demo (`02–03/01/2027`)

1. **Chạy Pre-flight Check (30 phút trước Demo):**
   - `python -B scripts/w07_a4/demo_risk_guard.py` (xác nhận `all_failure_probes_rejected = true` và `3/3` checkpoint trong `w07_a2_demo_release_manifest.json` khớp 100% `SHA-256`).
   - `python -B -m pytest tests/w07_a4 -v` (xác nhận `100% PASSED`).
2. **Tránh lỗi `#50`:** Khi trình diễn FL `1D-CNN`, bắt buộc dùng luồng phân vùng **dựng cửa sổ trước khi chia** hoặc **chia theo block thời gian** (không chạy chia IID từng dòng cho `sequence_3d`).
3. **Tránh lỗi `#53` vs `#61`:** Đối chiếu khớp `model_id` (`cnn1d_seq v2.0.0` vs `mlp_baseline v1.0.0`) giữa FL Server, Client và `w07_a2_demo_release_manifest.json` trước khi khởi động cụm; nếu cần fallback tức thời, chuyển đồng bộ về `mlp_23f` (`47.85 KiB`, `0.00114 ms/khung`).
4. **Tránh OOM trên Windows:** Chỉ dùng `CausalSequenceDataset` dạng lazy khi nạp lát cắt lớn và giới hạn cụm Demo ở `K = 3..5` Client theo `RUNBOOK`.

---

## 5. Bằng chứng Kiểm thử & Vệ sinh Kho mã

- **Kiểm thử tự động:** `pytest tests/w07_a4 -v` đạt **100% PASSED** (lưu sạch không chứa đường dẫn cá nhân tại `results/w07_a4/test_results.txt`).
- **Vệ sinh kho mã:** Cô lập tuyệt đối trong `scripts/w07_a4/`, `tests/w07_a4/`, `results/w07_a4/`, `reports/a4/week07/`; **UTF-8 không BOM**, xuống dòng **LF**, **0 đường dẫn máy cá nhân**, **0 dữ liệu HCRL thô**, `results/w07_a4/SHA256SUMS.txt` khớp 100%.
