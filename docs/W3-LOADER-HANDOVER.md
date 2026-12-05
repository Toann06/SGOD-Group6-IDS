# W3-LOADER-HANDOVER — Kiểm thử đầu ra Pipeline W3-C1 và PyTorch DataLoader cho IDS

**Ngày bàn giao:** 05/12/2026  
**Branch thực hiện:** `work/W3-loader-testing` (tách từ `main` tại commit `e2c1f24`)  
**Trạng thái kết luận:** **Ready for IDS** (cho interface `hcrl_frame_18` qua `W3Dataset` / PyTorch `DataLoader`; còn 2 bài test tùy chọn chờ file HCRL raw đầy đủ qua `SGOD_HCRL_RAW` và mô hình CNN IDS chính thức từ nhóm A qua `SGOD_CNN_FILE`).

---

## 1. Mục đích và phạm vi task

Task **"Kiểm thử đầu ra và DataLoader trên mẫu dữ liệu thật/trường hợp biên, bàn giao cho IDS"** nhằm xác minh rằng đầu ra của pipeline tiền xử lý `src/w3_c1.py` (profile `hcrl_frame_18`, schema `1.0.0`) và lớp đọc dữ liệu PyTorch `W3Dataset` (`src/w3_loader.py`) đáp ứng đầy đủ hợp đồng đầu vào cho mô hình IDS:

- **Kiểm tra đầu ra pipeline (`src/w3_c1.py`):** schema `1.0.0`, profile `hcrl_frame_18`, thứ tự 18 feature (`FRAME_FEATURES_WITH_ID`), không rò rỉ cột nhãn/metadata (`EXCLUDED_FIELDS`, `split`), dtype (`X: float32`, `y: int64`), số lượng mẫu, label mapping (`binary` và `multiclass`), nhất quán giữa `X.npy`, `y.npy`, `features_with_label.csv`, `metadata.csv`, `batches/`, `report.json` và `summary.json`.
- **Kiểm tra dữ liệu lỗi và bất thường:** `NaN`, `+Inf`, `-Inf`, nhãn ngoài miền/âm/lệch metadata, `attack_type` không hợp lệ, `timestamp` không hữu hạn hoặc đi lùi, `source_line` sai thứ tự.
- **Kiểm tra DataLoader & interface IDS:** đọc được split (`train`, `val`, `test`) ở cả chế độ từng frame `(B, 18)` và cửa sổ tuần tự nhân quả `(B, L, 18)` với nhãn `y` hình dạng `(B,)` kiểu `torch.int64`; hỗ trợ `shuffle=True`, `drop_last=True`, negative indexing, xử lý split rỗng; chạy smoke forward pass không huấn luyện qua `torch.nn.Conv1d` ở chế độ `eval()` + `torch.inference_mode()`.
- **Kiểm tra ranh giới chuỗi liên tục và split:** không có cửa sổ sequence nào vượt qua ranh giới `source_file`, dòng vật lý bị thiếu (`source_line` nhảy bước > 1), khoảng trống thời gian `> GAP_SECONDS` (`1.0s` — trong khi `dt == 1.0s` vẫn giữ liên tục), hoặc ranh giới `train` / `val` / `test` (có purge gap và tập khóa `(source_file, source_line)` rời nhau từng đôi một).
- **Xác minh chống rò rỉ `StandardScaler`:** `scaler.json` chỉ fit trên IAT hợp lệ của tập `train` (`fit_split == "train"`), transform đồng nhất trên cả `train`/`val`/`test`, và không thay đổi khi sửa timestamp ở `val`/`test`.
- **Kiểm thử trường hợp biên:** file rỗng (0 byte), thiếu cột, thừa cột/thiếu trường trong dòng CSV, sai format CSV/TXT/JSON/NPY, sai nhãn, sai kích thước/dtype, file bị cắt cụt hoặc hỏng.
- **Ngoài phạm vi (không thực hiện):** không huấn luyện lại CNN hoặc Federated Learning; không thay đổi schema, label mapping hay logic tiền xử lý có sẵn của `src/w3_c1.py`, `src/c1_cleaner.py`, `src/preprocessing/*`; không chạy toàn bộ dataset HCRL 17,56 triệu dòng.

---

## 2. Các file source/test/tài liệu đã tạo hoặc chỉnh sửa

Công việc được tiếp quản từ phần Codex đã tạo trước đó trên branch `work/W3-loader-testing` (`src/w3_loader.py`, `tests/test_w3_loader.py`), hoàn thiện kiểm tra biên trong loader, bổ sung đầy đủ các bài test còn thiếu và hoàn thiện tài liệu bàn giao này.

| File | Trạng thái so với `main` (`e2c1f24`) | Vai trò |
|---|---|---|
| `src/w3_loader.py` | **File mới** | Định nghĩa `W3Dataset(torch.utils.data.Dataset)` đọc 1 split đầu ra W3-C1 (`hcrl_frame_18`), xác thực chặt chẽ `report.json`, `X.npy`, `y.npy`, `metadata.csv`, không NaN/Inf, không vượt ranh giới đoạn liên tục (`source_file`, `source_line`, `GAP_SECONDS = 1.0s`). |
| `tests/test_w3_loader.py` | **File mới** | Bộ kiểm thử `pytest` gồm 55 test cases kiểm tra đầu ra pipeline, `StandardScaler` Train-only, ranh giới sequence/split, DataLoader + smoke forward pass 1D-CNN, mẫu HCRL thật có sẵn trong repo (28 frame), 32 trường hợp export hỏng/lỗi, 10 trường hợp raw input lỗi, cộng 2 test tùy chọn (`SGOD_HCRL_RAW`, `SGOD_CNN_FILE`). |
| `docs/W3-LOADER-HANDOVER.md` | **File mới** | Tài liệu bàn giao hướng dẫn tích hợp, cài đặt, chạy test, kết quả thực tế và quy trình git/PR. |

> **Lưu ý:** Không có bất kỳ file tracked nào trên `main` bị chỉnh sửa hay ghi đè.

---

## 3. Bảng hướng dẫn chép file sau khi clone GitHub

Sau khi thành viên nhận bàn giao clone repository `SGOD-Group6-IDS` (từ `main` commit `e2c1f24` trở lên), chép đúng **3 file** sau vào các đường dẫn tương ứng tính từ thư mục gốc repository:

| STT | File nhận được | Đường dẫn đích trong repository | Thư mục đích phải tồn tại sẵn? |
|---:|---|---|---|
| 1 | `w3_loader.py` | `src/w3_loader.py` | Có (`src/`) |
| 2 | `test_w3_loader.py` | `tests/test_w3_loader.py` | Có (`tests/`) |
| 3 | `W3-LOADER-HANDOVER.md` | `docs/W3-LOADER-HANDOVER.md` | Có (`docs/`) |

Ví dụ kiểm tra cấu trúc sau khi chép (PowerShell tại thư mục gốc repo):

```powershell
Test-Path src/w3_loader.py
Test-Path tests/test_w3_loader.py
Test-Path docs/W3-LOADER-HANDOVER.md
```

Cả 3 lệnh đều phải trả về `True`.

---

## 4. Phân biệt file mới và file cần chỉnh sửa

- **Danh sách file MỚI hoàn toàn (3 file):**
  1. `src/w3_loader.py`
  2. `tests/test_w3_loader.py`
  3. `docs/W3-LOADER-HANDOVER.md`
- **Danh sách file CẦN CHỈNH SỬA trong repository hiện có:** **Không có (0 file).**

Toàn bộ module phụ thuộc (`src/w3_c1.py`, `src/c1_cleaner.py`, `src/preprocessing/feature_extraction.py`, `src/preprocessing/segment_utils.py`, `src/preprocessing/split_strategy.py`) đã có sẵn trên `main` và được tái sử dụng trực tiếp mà không sửa đổi.

---

## 5. Hướng dẫn tránh ghi đè source hiện có

1. **Không chép đè bất kỳ file nào ngoài 3 file ở Mục 3**, đặc biệt giữ nguyên:
   - `src/w3_c1.py`, `src/c1_cleaner.py`, toàn bộ `src/preprocessing/*`, `src/data_validation/*`
   - `tests/test_w3_c1.py`, `tests/preprocessing/*`, `tests/fixtures/*`
   - `data/`, `checkpoints/`, `outputs/`, `results/`, `models/`
2. **Kiểm tra trước khi chép** để chắc chắn chưa có file trùng tên:
   ```powershell
   git status
   Get-Item src/w3_loader.py, tests/test_w3_loader.py, docs/W3-LOADER-HANDOVER.md -ErrorAction SilentlyContinue
   ```
3. **Kiểm tra sau khi chép** bằng `git status --short`:
   - Kết quả hợp lệ **chỉ** hiển thị đúng 3 dòng `??` (untracked) tương ứng 3 file mới; **không** có dòng `M` (modified) nào trên source hiện có.
4. **Khi chạy pipeline `src.w3_c1` thủ công**, luôn truyền `--output-dir` là một thư mục **mới** nằm ngoài `data/raw` (ví dụ `data/processed/w3_loader_check01`) để không ghi đè dữ liệu hoặc kết quả cũ. Các bài test `pytest` chỉ ghi vào `tmp_path` tạm và tự dọn sạch.

---

## 6. Dependencies cần thiết

Yêu cầu **Python 3.10+** (đã kiểm thử thực tế với **Python 3.11.9 trên Windows**).

Các gói tối thiểu để chạy `src/w3_loader.py` và `tests/test_w3_loader.py`:
- Từ `requirements_w02_b2.txt`: `pandas>=2.0.0,<=2.3.3`, `numpy>=1.24.0,<=2.2.6`, `pytest>=7.0.0,<=9.2.0`, `scikit-learn>=1.3.0,<=1.7.2`, `scipy>=1.10.0,<=1.15.3`, `joblib>=1.3.0,<=1.6.0`
- Từ `requirements.txt` (cho DataLoader PyTorch & chạy toàn bộ repo tests): `torch>=1.12.0` (khuyến nghị bản CPU nhẹ nếu chỉ chạy test), `matplotlib>=3.5.0`, `requests>=2.28.0`

Thiết lập môi trường ảo `.venv` (đã nằm trong `.gitignore`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_w02_b2.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# Tùy chọn — chỉ cần nếu muốn chạy toàn bộ test của repo gồm tests/test_build_outputs.py:
.\.venv\Scripts\python.exe -m pip install matplotlib requests
```

Phiên bản đã kiểm thử thực tế trong môi trường xác minh:
- `Python 3.11.9`, `pytest 9.2.0`, `torch 2.15.0+cpu`, `numpy 2.2.6`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `scipy 1.15.3`, `joblib 1.6.0`, `matplotlib 3.11.2`, `requests 2.34.2`.

---

## 7. Lệnh chạy kiểm thử

Chạy tại thư mục gốc repository `SGOD-Group6-IDS`:

### 7.1. Chạy riêng bộ kiểm thử W3 Loader (mặc định, không cần file ngoài repo)

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_w3_loader.py -v
```

### 7.2. Chạy kèm kiểm thử pipeline W3-C1

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_w3_c1.py tests/test_w3_loader.py -v
```

### 7.3. Chạy toàn bộ bộ kiểm thử repository để xác minh không gây hồi quy

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q --tb=short
```

### 7.4. Chạy bổ sung với dữ liệu HCRL raw đầy đủ và/hoặc mô hình CNN IDS chính thức (khi có sẵn trên máy)

```powershell
# Bật kiểm thử tích hợp trên 15.000 frame đầu liên tiếp (3.000 dòng/file x 5 file HCRL raw):
$env:SGOD_HCRL_RAW = "data/raw"

# Bật forward pass trên file định nghĩa class CAN_CNN1D(input_features=18, num_classes=5):
$env:SGOD_CNN_FILE = "models/can_cnn1d.py"

.\.venv\Scripts\python.exe -m pytest tests/test_w3_loader.py -v -s
```

---

## 8. Kết quả PASS/FAIL thực tế

Tất cả các lệnh bên dưới đã được chạy trực tiếp trên branch `work/W3-loader-testing` ngày 05/12/2026:

| Lệnh đã thực thi | PASS | FAIL | SKIP | Thời gian | Ghi chú |
|---|---:|---:|---:|---:|---|
| `.\.venv\Scripts\python.exe -m pytest tests/test_w3_loader.py -v` | **53** | **0** | **2** | 24.15s | 2 SKIP là `test_real_loader` (chưa đặt `SGOD_HCRL_RAW`) và `test_cnn_forward` (chưa đặt `SGOD_CNN_FILE`). |
| `.\.venv\Scripts\python.exe -m pytest tests/test_w3_c1.py -v` | **15** | **0** | **1** | 19.59s | 1 SKIP là `test_real_prefix` (chưa đặt `SGOD_HCRL_RAW`). |
| `.\.venv\Scripts\python.exe -m pytest tests -q --tb=short` | **278** | **0** | **3** | 42.20s | Toàn bộ test trong `tests/` đều PASS, 0 lỗi hồi quy. |

### Chi tiết các hạng mục đã PASS trong `tests/test_w3_loader.py` (53 PASS):

- **Đầu ra pipeline (`test_pipeline_output_contract[binary/multiclass]` — 2 PASS):** xác minh schema `1.0.0`, profile `hcrl_frame_18`, `feature_order`, loại trừ cột leakage, `float32`/`int64`, label mapping, đối chiếu `X.npy`/`y.npy` với `features_with_label.csv`, ghép `batches/X_batch_*.npy` & `batches/y_batch_*.npy`, kiểm tra thuộc tính `W3Dataset`.
- **`StandardScaler` chỉ fit trên Train (`test_standard_scaler_fit_train_only_no_leakage` — 1 PASS):** xác minh `fit_split == "train"`, `n_samples_seen`, `mean`/`var`/`scale` khớp độc lập với IAT Train (khác rõ rệt so với toàn bộ Train+Val+Test), `iat_scaled` trên cả 3 tập dùng đúng tham số Train, và `scaler.json` bất biến hoàn toàn khi thay đổi timestamp Val/Test.
- **Ranh giới sequence & split (`test_batches_and_boundaries[None,1,4,150]` + `test_sequence_boundaries_direct_metadata_and_gap_threshold` — 5 PASS):** đối chiếu cả oracle `timing.csv` và kiểm tra trực tiếp từng window với `metadata.csv`: cùng `source_file`, `source_line` tăng đúng `+1`, `0 <= dt <= 1.0s`; `dt == 1.0s` giữ liên tục, `dt == 1.001s` và dòng hỏng bị loại đều cắt đoạn; khóa `(source_file, source_line)` rời nhau giữa `train`/`val`/`test` và đúng thứ tự thời gian từng nguồn.
- **DataLoader & interface IDS (`test_binary_frame_and_empty_split`, `test_dataloader_ids_interface_shuffle_and_cnn1d_smoke` — 2 PASS):** frame mode `(B, 18)` và sequence mode `(B, L, 18)`, `shuffle=True` với `Generator`, `drop_last=True`, negative indexing, reject `sequence_length` sai (`-1`, `0`, `True`, `False`), reject tên split không hợp lệ (`../train`), split rỗng (`val`), và smoke forward pass không huấn luyện qua `torch.nn.Conv1d` + `cross_entropy` ở `eval()` + `torch.inference_mode()`.
- **Tích hợp mẫu CAN HCRL thật có sẵn trong repo (`test_tracked_real_hcrl_samples_integration` — 1 PASS):** sử dụng **28 frame HCRL thật** đã được track trong repo (`data/samples/b2/sample_10.csv` [10 frame] + `outputs/w02_b3/labeled_sample.csv` [18 frame]) đủ 5 nguồn và 5 lớp (`normal`, `dos`, `fuzzy`, `gear`, `rpm`), bao gồm frame thật `DLC=2` (`05f0` từ `normal_run_data.txt`). Xác minh `clean` 28/28 hợp lệ, `StandardScaler` fit chỉ trên IAT Train thật, và từng frame đọc ra từ `W3Dataset` / `DataLoader` khớp chính xác 18 feature + `payload_mask` + nhãn đa lớp.
- **Trường hợp biên export hỏng (`test_damaged_export` — 32 PASS):** file rỗng (`metadata.csv`, `X.npy`, `y.npy`, `report.json`), JSON hỏng/thiếu key, NPY hỏng/bị cắt cụt/thiếu file, thiếu cột/thừa cột/dòng cụt ở metadata, sai `feature_order`, sai dtype (`X: float64`, `y: int32`), sai shape (`(N, 17)`, `y` 2D, lệch số dòng `X`/`y` hoặc `metadata`), `NaN`/`+Inf`/`-Inf` trong `X`, nhãn lỗi (`5`, `-1`, lệch `metadata`), `attack_type` không hợp lệ, `timestamp` `NaN`/`Inf`/đi lùi, `source_line` sai thứ tự, sai `label_mapping`, sai `label_counts`.
- **Trường hợp biên raw input hỏng (`test_raw_rejection` — 10 PASS):** file rỗng, thiếu trường, CSV lỗi ngoặc kép, payload byte không phải hex, flag không hợp lệ (`X`), DLC > 8 (`9`), lệch độ dài payload so với DLC, CAN ID vượt 29 bit (`20000000`), lỗi encoding UTF-8 (`\xff\xfe`), và sai định dạng dòng `normal_run_data.txt`.

---

## 9. Các trường hợp chưa kiểm thử được và lý do (kèm ghi nhận ngoài phạm vi)

### 9.1. Các bài test chưa thực thi được tại máy này

1. **Tích hợp trên chuỗi liên tiếp 15.000 frame HCRL raw thật (`test_real_loader` và `test_real_prefix` — SKIPPED):**
   - **Lý do:** Thư mục `data/raw/` trong repository chỉ chứa `.gitkeep` (5 file HCRL gốc bị `.gitignore` vì kích thước lớn ~17,56 triệu dòng và không lưu trên GitHub).
   - **Đã bù đắp một phần:** Đã kiểm thử tích hợp thực tế trên **28 frame HCRL thật** có sẵn trong repo (`data/samples/b2/sample_10.csv` + `outputs/w02_b3/labeled_sample.csv`). Tuy nhiên, 28 frame này là mẫu rải rác (không đủ chuỗi liên tiếp dài 50 frame cho `sequence_length=50`).
   - **Cách chạy khi có dữ liệu:** Đặt `$env:SGOD_HCRL_RAW = "<thư mục chứa 5 file HCRL raw>"` và chạy lại `pytest tests/test_w3_loader.py -v -s`.
2. **Forward pass trên mô hình CNN IDS chính thức của nhóm A (`test_cnn_forward` — SKIPPED):**
   - **Lý do:** Thư mục `models/` trên `main` (và toàn bộ các branch remote hiện có) chỉ chứa `.gitkeep`; chưa có file source mô hình `CAN_CNN1D` chính thức trong repository.
   - **Đã bù đắp một phần:** Đã chạy smoke forward pass không huấn luyện qua một mạng `torch.nn.Conv1d` nhỏ trong `tests/test_w3_loader.py` để xác minh shape `(B, L, 18)` / `(B, 18)`, dtype `float32`/`int64`, tính liên tục bộ nhớ và đầu ra logits hữu hạn.
   - **Cách chạy khi có mô hình thật:** Đặt `$env:SGOD_CNN_FILE = "<đường dẫn file chứa class CAN_CNN1D>"` và chạy lại `pytest tests/test_w3_loader.py -v`.
3. **Chạy toàn bộ 17,56 triệu frame HCRL (Full-scale stress test):**
   - **Lý do:** Nằm ngoài phạm vi task (yêu cầu không chạy lại dataset hàng triệu frame khi không cần thiết và không có dữ liệu raw đầy đủ trong repo).

### 9.2. Ghi nhận kỹ thuật / vấn đề ngoài phạm vi cần lưu ý khi tích hợp IDS

- **Độ chính xác `float32` cho CAN ID 29 bit (đã ghi nhận tại `docs/W3-C1.md`):** Profile `hcrl_frame_18` lưu `can_id_int` trong `X.npy` dưới dạng `float32`; với CAN ID 11 bit chuẩn HCRL (`0x000..0x7FF`) hoàn toàn chính xác, nhưng nếu mở rộng sang CAN ID 29 bit (`> 2^24`) thì cần truy vết bằng chuỗi hex trong `clean/frames.csv`.
- **IAT chuẩn hóa nằm ở `timing.csv`, không nằm trong `X.npy` (18 cột):** `W3Dataset` hiện phục vụ profile `hcrl_frame_18` (18 cột hoàn toàn hữu hạn, không có `NaN`). Nếu nhóm A chuyển sang profile 23/22 cột có temporal features (`Baseline-A`/`Baseline-B`), cần chờ chốt quyết định `DEC-008` (chính sách xử lý `NaN` đầu segment, xem `tests/preprocessing/test_w03_b2_ids_contract.py`) trước khi mở rộng loader.
- **Thiếu mô hình CNN IDS trong `models/`:** Nhóm A cần commit kiến trúc CNN chính thức vào `models/` để chạy tích hợp cuối cùng bằng `test_cnn_forward`.

---

## 10. Hướng dẫn thành viên nhận code tự tạo branch, commit, push và mở Pull Request

Thành viên phụ trách thực hiện các bước sau trên máy cá nhân:

### Bước 1: Đồng bộ `main` mới nhất và tạo branch làm việc mới

```powershell
git checkout main
git pull origin main
git checkout -b feature/P1-W3-loader-testing
```

*(Hoặc dùng tên branch theo quy ước nhóm, ví dụ `feature/W3-loader-testing`.)*

### Bước 2: Chép đúng 3 file bàn giao vào repository

Chép 3 file theo bảng ở Mục 3:
- `src/w3_loader.py`
- `tests/test_w3_loader.py`
- `docs/W3-LOADER-HANDOVER.md`

Kiểm tra nhanh chỉ có đúng 3 file mới, không chạm vào file khác:

```powershell
git status
```

### Bước 3: Tự chạy kiểm thử xác nhận trước khi commit

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_w3_loader.py -v
.\.venv\Scripts\python.exe -m pytest tests -q --tb=short
```

*(Nếu máy có sẵn 5 file HCRL raw trong `data/raw`, đặt `$env:SGOD_HCRL_RAW = "data/raw"` trước khi chạy để xác nhận thêm `test_real_loader` PASS.)*

### Bước 4: Stage, commit và push branch lên GitHub

```powershell
git add src/w3_loader.py tests/test_w3_loader.py docs/W3-LOADER-HANDOVER.md
git commit -m "feat(W3-loader): add W3Dataset loader, edge-case test suite, and IDS handover doc"
git push -u origin feature/P1-W3-loader-testing
```

### Bước 5: Mở Pull Request trên GitHub

1. Truy cập repository `SGOD-Group6-IDS` trên GitHub và chọn **Compare & pull request** từ branch `feature/P1-W3-loader-testing` vào `main`.
2. Điền mô tả PR gồm:
   - Danh sách 3 file mới (`src/w3_loader.py`, `tests/test_w3_loader.py`, `docs/W3-LOADER-HANDOVER.md`).
   - Kết quả chạy `pytest` thực tế trên máy của bạn (số PASS/FAIL/SKIP, có chạy với `SGOD_HCRL_RAW` hay chưa).
   - Tham chiếu tài liệu bàn giao `docs/W3-LOADER-HANDOVER.md`.
3. Gán reviewer (nhóm A / B / C phụ trách nghiệm thu) và **chỉ merge sau khi review hoàn tất**.
