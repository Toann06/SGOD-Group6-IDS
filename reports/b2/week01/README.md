# SGOD-P1-W01-B2

## 1. Mục tiêu

Khảo sát dữ liệu CAN Bus thực tế, xây dựng schema v1, xác định label mapping và cung cấp 10 bản ghi mẫu phục vụ các nhiệm vụ tiếp theo của dự án SGOD.

## 2. Dataset

HCRL Car-Hacking Dataset.

Nguồn dữ liệu:
https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset

## 3. Sản phẩm bàn giao

| Thành phần | Đường dẫn từ thư mục gốc repository |
|---|---|
| Schema và label mapping | `docs/preprocessing/schema_v1.md` |
| 10 bản ghi mẫu | `data/samples/b2/sample_10.csv` |
| Công cụ tạo dữ liệu mẫu | `src/preprocessing/tools/export_sample_10.py` |
| Công cụ kiểm tra schema | `src/preprocessing/tools/validate_sample_10.py` |
| Công cụ đối chiếu dữ liệu gốc | `src/preprocessing/tools/verify_source.py` |
| Cấu hình đường dẫn | `src/preprocessing/paths.py` |

## 4. Cấu trúc dữ liệu

- 5 nguồn dữ liệu.
- 10 bản ghi mẫu.
- 6 bản ghi normal.
- 4 bản ghi attack.
- 15 cột trong schema chuẩn hóa.
- Flag R → Label 0 (Normal).
- Flag T → Label 1 (Attack).

## 5. Hướng dẫn sử dụng

Khuyến nghị Python 3.10.

Thực hiện các lệnh từ thư mục gốc repository.

### Chuẩn bị dataset

Đặt 5 file dữ liệu gốc trong `data/raw/`:

- DoS_dataset.csv
- Fuzzy_dataset.csv
- gear_dataset.csv
- RPM_dataset.csv
- normal_run_data.txt

Hoặc cấu hình biến môi trường SGOD_DATA_DIR.

Windows CMD:

```cmd
set "SGOD_DATA_DIR=D:\path\to\dataset"
```

Linux/macOS:

```bash
export SGOD_DATA_DIR=/path/to/dataset
```

### Kiểm tra cú pháp

```bash
python -m compileall -q src/preprocessing
```

### Kiểm tra dữ liệu mẫu

```bash
python -m src.preprocessing.tools.validate_sample_10
```

### Đối chiếu với dữ liệu gốc

```bash
python -m src.preprocessing.tools.verify_source
```

### Tạo lại dữ liệu mẫu khi cần thiết

```bash
python -m src.preprocessing.tools.export_sample_10
```

Lưu ý: Lệnh tạo lại dữ liệu mẫu có thể ghi đè file sample_10.csv hiện tại.

## 6. Kết quả kiểm thử

Kiểm thử sau khi tách riêng nhiệm vụ W01-B2:

- Kiểm tra cú pháp: PASS.
- Schema: OK.
- Số bản ghi: 10.
- Normal: 6.
- Attack: 4.
- Nguồn dữ liệu: 5 file.
- Label mapping: OK.
- DLC và DATA: OK.
- Source verification: 10/10 PASS.
- Failed records: 0.

## 7. Giới hạn

- Không đưa dataset gốc lên repository.
- File sample_10.csv chỉ dùng để minh họa schema.
- Không sử dụng 10 bản ghi để đánh giá hiệu năng IDS.
- Kết quả kiểm thử không đại diện cho toàn bộ dataset.
- Schema cần được review trước khi sử dụng trong pipeline.

## 8. Trạng thái bàn giao

- Implementation: Completed.
- Local verification: Passed.
- Pull Request: Pending review.

Phạm vi bàn giao chỉ bao gồm nhiệm vụ SGOD-P1-W01-B2. Các chức năng feature extraction, preprocessing pipeline và leakage-safe split thuộc nhiệm vụ tuần 2.