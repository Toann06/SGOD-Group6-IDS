# PARTITION_ASSUMPTIONS — SGOD-P2-W04-B1 (REQ-05)

Phiên bản: 1.0.0 · Owner: B1 · Reviewer dự kiến: B2 · Seed: 42 · K mặc định: 5

## 1. Định nghĩa "client"
HCRL Car-Hacking là **một xe, không có ranh giới client tự nhiên**. Client ở đây là **mã thí nghiệm mô phỏng**
(`iid-01..05`, `label-01..05`, `time-01..05`), không phải xe/ECU thật và không phải file nguồn.
Đây là giả định cho tới khi mentor chốt **DEC-004**.

## 2. Phạm vi dữ liệu
- Chỉ chia **split `train`** của split purged temporal của B2 (70/15/15, gap 1%, seed 42, `shared_tail=exclude`).
- Không dòng nào của val / test / purged / excluded_shared_tail được ghi vào file client (kiểm tra tự động mỗi lần chạy).
- Danh tính quan sát = `(source_file, source_line)`, `source_line` 0-based như `can_parser.py`.
- Chỉ lưu **chỉ mục**, không lưu payload. Tensor/feature vẫn do pipeline C1/C2 tạo.

Số liệu thật (17,558,346 dòng; khớp `preprocess_summary.json` của B2):

| | normal | dos | fuzzy | gear | rpm | tổng |
|---|---|---|---|---|---|---|
| train | 8,117,311 | 412,908 | 381,379 | 419,915 | 445,902 | **9,777,415** |
| val | 1,599,275 | 83,577 | 44,696 | 81,611 | 103,321 | 1,912,480 |
| test | 1,714,889 | 81,566 | 60,061 | 80,384 | 90,324 | 2,027,224 |

Tỉ lệ attack trong train: **17.0%**. Mỗi loại tấn công chỉ nằm trong **một** file nguồn, nên skew theo nhãn tấn công cũng là skew theo nguồn.

## 3. Các kịch bản

| Scenario | Giả định | Cách xây | Dùng để |
|---|---|---|---|
| `iid_K5_seed42` | IID | Xáo trộn theo seed, chia vòng tròn **trong từng lớp** (lệch ≤ 1 dòng/lớp) | Baseline FedAvg |
| `label_K5_a{1.0,0.5,0.1}_seed42` | Non-IID label skew (Dirichlet thuần) | Mỗi lớp (normal, dos, fuzzy, gear, rpm) chia theo Dir(α) trên K client; bốc lại cho tới khi mỗi client ≥ 10,000 dòng và ≥ 1,000 dòng attack | Heterogeneity mạnh, **kèm lệch kích thước** |
| `label_K5_a{1.0,0.5,0.1}_nsiid_seed42` | Non-IID label skew, **normal chia đều** | Như trên nhưng lớp normal (83% train) chia đều; chỉ các lớp tấn công lệch | **Khuyến nghị cho thử nghiệm FL đầu tiên**: client cùng cỡ, khác nhau ở loại tấn công |
| `time_K5_seed42` | Non-IID theo thời gian | Mỗi nguồn cắt thành K đoạn **liên tục**, đoạn gán cho client theo offset ngẫu nhiên có seed | Drift theo thời gian |

Chỉ số lệch: `mean_tv_distance_to_global` (khoảng cách biến thiên toàn phần giữa phân phối lớp của client và của toàn train, 0 = IID):
iid 0.000 · time 0.008 · label-nsiid α=1.0 / 0.5 / 0.1 = 0.055 / 0.086 / 0.155 · label thuần α=1.0 / 0.5 / 0.1 = 0.230 / 0.219 / 0.474.

## 4. Hạn chế đã biết (ghi để reviewer chấm)
1. **Dirichlet thuần gây lệch kích thước.** Normal chiếm 83% nên một client có thể nhận 6.3M dòng (α=1.0) trong khi client khác 0.5M. Đó là lý do có biến thể `nsiid`.
2. **α=0.1 gần suy biến.** Với `label_K5_a0.1_seed42`, một client chỉ có 0.6% attack và một client có 99.9999% attack. Chỉ dùng làm stress test.
3. **IID là IID theo lớp, không theo thời gian.** Dòng bị xáo trộn ngẫu nhiên nên mất thứ tự thời gian. Baseline có đặc trưng temporal (cửa sổ) phải dùng `time` hoặc dựng cửa sổ **trước** khi chia (chưa quyết định, xem mục 5).
4. **`time` có thể vắt qua khoảng trống timestamp**: Fuzzy có một khoảng trống 2,539 s, DoS 22 s (theo `preprocess_summary.json`). Một đoạn liên tục có thể chứa khoảng trống đó. Chưa tách theo `segment_id`.
5. **Split của B2 theo tỉ lệ thời gian, không theo số dòng**, nên số dòng thực tế lệch 70/15/15 (ví dụ Fuzzy: train 73.6%, val 11.5%, test 13.3% trên phần không thuộc shared tail). Không thuộc phạm vi B1, đã ghi để B2 xem lại.
6. **Loại shared tail = loại 891,068 dòng × 4 file = 3,564,272 dòng (≈20% dữ liệu)**. Quyết định này còn tạm (DEC-002), ảnh hưởng lớn tới kích thước train.
7. Không oversample trước khi chia (theo kế hoạch W02-B3). Mất cân bằng 83/17 do client tự xử lý khi huấn luyện.

## 5. Blocker / quyết định chưa chốt

| ID | Nội dung | Giả định hiện tại | Cần ai chốt |
|---|---|---|---|
| DEC-004 | Client là gì, kịch bản Non-IID nào là chính thức | Mô phỏng; chạy cả 3 kiểu | A2/A3/mentor |
| DEC-003 | Nhị phân hay đa lớp | Giữ cả `label` (nhị phân) và `attack_type` (5 lớp); skew tính trên 5 lớp | A2/A3 |
| DEC-002 | Xử lý shared tail | `exclude` (B1 duyệt miệng ở c125781, **chưa có mentor**) | mentor |
| DEC-008 | Phân số split / gap / điền NaN | 70/15/15, gap 1%, seed 42 | mentor |
| K | Số client | 5 (chưa khớp W04-A1/C4) | A1/C4 |
| Interface | Shape tensor, định dạng weights (`model_interface`) | Output là chỉ mục nên không phụ thuộc shape | A1 (mốc 09/12) |

Nếu DEC-002 hoặc DEC-008 đổi: chạy lại `build_index` rồi `partition_data` (khoảng 1 phút), các hash sẽ đổi.

## 6. Tái lập và toàn vẹn
- `input_index_fingerprint_sha256` (hash nội dung chỉ mục) và `train_membership_hash_sha256` nằm trong `partition_map.json`; mỗi client có `membership_hash_sha256`.
- Chạy lại cùng seed/config cho `checksums.sha256` **giống hệt** (đã kiểm tra).
- Phương pháp hash: SHA-256 của mảng khóa int64 đã sắp xếp. **Khác** phương pháp hash danh tính của `split_manifest.py` (SHA-256 từng `source_file|source_line`), nên không so trực tiếp với `membership_hashes` của B2; cần so thì thêm bước chuyển đổi.
