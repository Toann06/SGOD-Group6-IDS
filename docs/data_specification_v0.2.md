# Data specification v0.2: HCRL Car-Hacking (SGOD-P1-W02-B1)

Phiên bản: v0.2 (16/11/2026; v0.1 chưa có kết quả đoạn đuôi). Trạng thái: **bản nháp, chờ reviewer (B2) và mentor chốt các mục ở phần 9**.
REQ liên quan: REQ-02. Kế thừa: schema v1 (B2), input contract và EDA v1 (B3), xác minh nguồn (B1).

Quy ước nhãn trong tài liệu: **[ĐO]** số liệu lấy trực tiếp từ kết quả chạy trên dữ liệu thật; **[SUY RA]** tính từ số [ĐO]; **[ĐỀ XUẤT]** chưa ai chốt.

## 1. Nguồn dữ liệu và toàn vẹn

5 file HCRL Car-Hacking, tải 13/11/2026 (B1). Dữ liệu raw **không** nằm trong repo (điều khoản HCRL không nêu rõ quyền phân phối lại).

| File | SHA-256 |
|---|---|
| DoS_dataset.csv | `09bf3136647b1d846d13c374f26208f06ffeba18369093fc57c8076fc56b795e` |
| Fuzzy_dataset.csv | `a0e78dff6365a1ad3d314973f1ac5879b57f9b80c40eb07b1e3bbe4aeddaecfe` |
| gear_dataset.csv | `b4eba43605fff337117ff30e13c33f63b56eec3b00927c8bccb31192df3bee23` |
| RPM_dataset.csv | `6718c6cb0a5fe6bdf0e966a680f1d6d7d79c063d603254d6118c16aaeb74974d` |
| normal_run_data.txt | `efbbafbf8e965c0d2f75eb97f1d118d0ae1c4b9f3077a6c4c000a26eb5be97ea` |

[ĐO] Bảng B1 (13/11) và bảng B3 (15/11) cho cùng 5 giá trị SHA-256. Điều kiện sử dụng (license) **chưa được mentor xác nhận** (phần 9, mục D1).

## 2. Định dạng file nguồn

| File | Định dạng | Flag gốc |
|---|---|---|
| 4 file `*_dataset.csv` | Không header: `timestamp, can_id, dlc, <dlc byte data>, flag` | `R` hoặc `T` |
| `normal_run_data.txt` | `Timestamp: <ts> ID: <id> <trường phụ> DLC: <n> <byte data>` | Không có |

Trường phụ `000` trong normal TXT chưa xác định được ý nghĩa; parser giữ lại trong `extra_field`, không dùng làm feature.

## 3. Schema chuẩn hóa (kế thừa schema v1 của B2, 17 cột)

15 cột của B2 (`timestamp, can_id, dlc, data_0..data_7, flag_raw, label, attack_type, source_file, source_line`) cộng **2 cột đề xuất** (do `scripts/preprocess.py` ghi ra):

| Cột | Kiểu | Ghi chú |
|---|---|---|
| `label_provenance` | string | `observed_flag` (4 file CSV) hoặc `inferred_from_source` (normal TXT). **[ĐỀ XUẤT]** thêm vào schema v2 để tách nhãn quan sát khỏi nhãn suy ra; cần B2 đồng ý. |
| `segment_id` | integer | 0, 1, ... tăng thêm 1 sau mỗi khoảng timestamp > ngưỡng (mặc định 1 giây) trong cùng file. **[ĐỀ XUẤT]** chỉ để **đánh dấu** gap, không cắt dữ liệu; cho phép quyết định D3 sau này mà không phải chạy lại parse. **[ĐO]** trong 4 file CSV, `segment_id = 1` chính là đoạn đuôi dùng chung ở phần 7. |

Quy tắc kiểu: `timestamp` giữ dạng chuỗi thập phân (so khớp chính xác, tránh sai số float); `can_id` chuỗi hex lowercase; `data_i` là hex 2 ký tự hoặc null khi `i >= dlc`.

## 4. Quy tắc parse và kiểm tra bản ghi

Triển khai tại `scripts/can_parser.py` và `scripts/preprocess.py`. Dòng vi phạm bị **báo lỗi kèm lý do, không tự sửa, loại khỏi file đầu ra** và ghi vào `errors.csv` (file, số dòng, lý do, nội dung dòng cắt 200 ký tự).

| Mã lỗi | Điều kiện |
|---|---|
| `csv_too_few_fields` | CSV có dưới 5 trường |
| `invalid_timestamp_or_dlc` / `invalid_timestamp` | Không phải số hữu hạn |
| `dlc_out_of_range` | DLC ngoài 0..8 |
| `invalid_can_id` | CAN ID không phải hex |
| `csv_field_count_does_not_match_dlc` | Số trường ≠ 4 + DLC |
| `invalid_payload_byte` | Byte data không phải 2 ký tự hex |
| `invalid_flag` | Flag CSV không phải R/T |
| `invalid_normal_format` | Dòng normal TXT không khớp mẫu |
| `normal_payload_count_does_not_match_dlc` | Số byte ≠ DLC trong normal TXT |

Byte thiếu do DLC < 8 **không phải lỗi** (để null). Không được giả định payload luôn 8 byte.

## 5. Ánh xạ nhãn

| Nguồn | Flag | `label` | `attack_type` | Loại nhãn |
|---|---|---:|---|---|
| 4 file CSV | R | 0 | normal | quan sát |
| DoS / Fuzzy / gear / RPM | T | 1 | dos / fuzzy / gear / rpm | quan sát |
| normal_run_data.txt | không có | 0 | normal | **suy ra từ tên file** |

Nhãn của normal TXT (988.871 bản ghi) phải được báo cáo tách riêng khỏi nhãn quan sát trong mọi thống kê và đánh giá.

## 6. Số liệu mô tả dữ liệu thật

Nguồn: B3 EDA v1 (chạy 15/11) và B1 verify (13/11). Bảng đầy đủ: `outputs/eda_real/tables/eda_summary_by_file.csv`.

| File | Hợp lệ | Normal (0) | Attack (1) | % attack | CAN ID khác nhau |
|---|---:|---:|---:|---:|---:|
| DoS | 3.665.771 | 3.078.250 | 587.521 | 16,03 | 27 |
| Fuzzy | 3.838.860 | 3.347.013 | 491.847 | 12,81 | 2.048 |
| gear | 4.443.142 | 3.845.890 | 597.252 | 13,44 | 26 |
| RPM | 4.621.702 | 3.966.805 | 654.897 | 14,17 | 26 |
| normal TXT | 988.871 | 988.871 | 0 | không áp dụng | 27 |
| **Tổng** | **17.558.346** | **15.226.829** | **2.331.517** | 13,28 trên toàn bộ hợp lệ | |

[ĐO] Tổng 17.558.347 dòng đọc, 1 dòng malformed (`normal_run_data.txt`, dòng 988872, `invalid_normal_format`). Không có timestamp giảm hay trùng liền kề ở cả 5 file.

DLC [ĐO]: tất cả bản ghi hợp lệ có DLC thuộc {2, 5, 6, 8}. DoS/gear/RPM chỉ có 2 và 8; Fuzzy có thêm DLC 5 (53.451) và DLC 6 (chỉ 3 bản ghi); normal TXT có 2, 5, 8.

## 7. Khoảng timestamp (gap) và đoạn đuôi dùng chung

[ĐO] Mỗi file CSV có đúng 1 khoảng timestamp > 1 giây; normal TXT không có (B3 15/11 và `preprocess.py` 16/11 cho cùng kết quả).

| File | Dòng bắt đầu sau gap | Độ dài gap | Dòng còn lại sau gap [SUY RA] |
|---|---:|---:|---:|
| DoS | 2.774.704 | 22,36 giây | 891.068 |
| Fuzzy | 2.947.793 | 2.539,48 giây | 891.068 |
| gear | 3.552.075 | 5.588,13 giây | 891.068 |
| RPM | 3.730.635 | 7.744,93 giây | 891.068 |

**Kết quả kiểm đoạn đuôi** (`analyze_tail_overlap.py`, chạy 16/11 trên 5 file raw đã khớp SHA-256; xem `outputs/tail_overlap/`):

- [ĐO] Đoạn đuôi dài 891.068 dòng, từ `1478200727.419470` đến `1478201209.058944` (481,64 giây, khoảng 8,0 phút).
- [ĐO] So từng dòng theo (timestamp, CAN ID, DLC, data): **891.068/891.068 dòng giống hệt ở cả 4 file**, 0 dòng khác, 0 lệch độ dài. SHA-256 của đoạn đuôi giống nhau ở cả 4 file (`8dc026b6b0253595fc77ebf4c712ac4088a8faa96ae20f86b47c2a2c89a904a7`).
- [ĐO] Flag của đoạn đuôi: **toàn bộ là `R`** ở cả 4 file (tổ hợp `RRRR` = 891.068; số T = 0). Đoạn đuôi là traffic bình thường.
- [ĐO] `normal_run_data.txt` có timestamp từ `1479121434.85` đến `1479121941.29`, 0 timestamp trùng đoạn đuôi. [SUY RA] nó nằm sau đoạn đuôi khoảng 920.226 giây (khoảng 10,65 ngày), nên đoạn đuôi **không** phải bản sao của normal TXT.

Hệ quả [SUY RA]:

| File | Attack (T) | Normal trước gap | Đoạn đuôi (R, trùng) | % attack toàn file | % attack phần trước gap |
|---|---:|---:|---:|---:|---:|
| DoS | 587.521 | 2.187.182 | 891.068 | 16,03 | 21,17 |
| Fuzzy | 491.847 | 2.455.945 | 891.068 | 12,81 | 16,69 |
| gear | 597.252 | 2.954.822 | 891.068 | 13,44 | 16,81 |
| RPM | 654.897 | 3.075.737 | 891.068 | 14,17 | 17,55 |

- Mọi bản ghi attack nằm **trước gap**; đoạn đuôi không chứa attack nào.
- Nếu đoạn đuôi chỉ tính một lần (bỏ 2.673.204 bản sao): 4 file CSV từ 16.569.475 còn 13.896.271 dòng, tỷ lệ attack từ 14,07% lên 16,78%; thêm normal TXT thì từ 17.558.346 còn 14.885.142 dòng, tỷ lệ attack từ 13,28% lên 15,66% (`outputs/eda_real/tables/dedup_totals.csv`).
- [SUY RA] Thời lượng trước gap khoảng 32,5 đến 41,1 phút, gần mô tả 30 đến 40 phút của tác giả; tổng thời lượng thô (47 đến 170 phút) không khớp vì có gap và đoạn đuôi 8 phút (B1 làm tròn 0,1 phút).

**Chưa biết:** nguyên nhân đoạn đuôi được nối vào cả 4 file; liệu phần trước gap của các file có trùng nhau hay không (chưa kiểm); quan hệ với khoảng trống cuối đợt tấn công mà poster ORNL nhắc tới (chưa đối chiếu).

## 8. Rủi ro dữ liệu cần xử lý trong preprocessing

1. **Mất cân bằng lớp**: attack 12,81% đến 16,03% mỗi file. Báo cáo Precision, Recall, F1, confusion matrix; không chỉ Accuracy.
2. **Nhãn suy ra** của normal TXT (phần 5).
3. **DLC biến thiên**: parse theo DLC, pad/null theo schema.
4. **Rò rỉ theo nguồn/ID**: mỗi file CSV chỉ chứa một loại tấn công. DoS attack có CAN ID `0000` (587.521, bằng đúng số nhãn T). Gear attack dùng ID `043f` và RPM attack dùng ID `0316`, nhưng hai ID này cũng xuất hiện ở bản ghi normal (207.289 và 216.334 bản ghi, [ĐO] từ bảng top-20), nên ID đơn lẻ không tách hoàn toàn hai lớp ở gear/RPM. Với DoS, ID `0000` gần như là nhãn.
5. **Đoạn đuôi trùng (đã đo)**: 891.068 dòng giống hệt, toàn nhãn R, có mặt ở cả 4 file. Chia theo file hoặc ngẫu nhiên theo dòng sẽ đưa cùng các dòng này vào cả train và test; gộp 4 file sẽ đếm chúng 4 lần và làm phình lớp normal (14.237.958 thành 11.564.754 sau khi bỏ bản trùng).
6. **Một xe duy nhất**: không có ranh giới client tự nhiên cho FL.

## 9. Quyết định chưa chốt, giả định và blocker

| # | Nội dung | Người chốt | Đề xuất tạm (chưa chốt) |
|---|---|---|---|
| D1 | License HCRL khi có công ty SGOD tham gia | Mentor, bằng văn bản | Chưa có; không phân phối lại dữ liệu raw |
| D2 | Dataset chính và dự phòng | Mentor, nhóm trưởng | HCRL chính, can-train-and-test dự phòng |
| D3 | Cách xử lý 4 gap và đoạn đuôi dùng chung | Mentor, nhóm B | Giữ nguyên dữ liệu thô. Trong dataset huấn luyện: chỉ dùng **một** bản đoạn đuôi (hoặc loại hẳn), không để đoạn đuôi nằm ở cả train và test, báo cáo metric cả khi có và không có đoạn đuôi. Cắt hay giữ vẫn chờ mentor |
| D4 | Binary hay multiclass | Mentor, A | Giữ cả `label` và `attack_type` trong schema |
| D5 | Cách chia client FL | Mentor, C | Chưa đề xuất; phải ghi rõ giả định Non-IID |
| D6 | Thêm cột `label_provenance` và `segment_id` vào schema v2 | B2 | Thêm cả hai |
| D7 | Xử lý dòng malformed | Nhóm B | Log và loại, không sửa |

Giả định: phần trước gap của các file được coi là độc lập nhau (chưa kiểm). Kết quả chỉ đúng cho đúng 5 file raw có SHA-256 ở phần 1. Số B3 và B1 được tin cậy sau khi đối chiếu chéo; chưa có reviewer độc lập xác nhận.

## 10. Tái lập

Đã chạy 16/11/2026 trên máy thành viên nhóm (Python 3.12.6), xem `outputs/real_run_provenance.md`.

    python -m unittest tests.test_tail_overlap tests.test_preprocess -v   # 13 test đạt; thêm test_build_outputs (cần pandas) là 14
    python scripts/analyze_tail_overlap.py --data-dir <raw> --output-dir outputs/tail_overlap
    python scripts/preprocess.py --data-dir <raw> --output-dir <thư mục ngoài repo> --gap-seconds 1   # ~1,7 GB
    python scripts/build_eda_outputs.py                                  # bảng và biểu đồ từ inputs/ (không cần raw)

[ĐO] `preprocess.py` cho 17.558.347 dòng đọc, 17.558.346 ghi, 1 malformed (`normal_run_data.txt` dòng 988872, dòng cuối bị cụt), 2 segment ở mỗi file CSV; khớp hoàn toàn với B3 EDA v1. Yêu cầu: Python 3.10+; `build_eda_outputs.py` cần pandas và matplotlib.
