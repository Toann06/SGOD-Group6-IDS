# EDA dữ liệu thật v0.2: phân phối nhãn và lỗi bản ghi (SGOD-P1-W02-B1)

Phiên bản v0.2 (16/11/2026), chờ reviewer. Quy tắc và định nghĩa: `data_specification_v0.2.md`.

**Nguồn số liệu:** (a) bảng B3 EDA v1 (15/11) và xác minh B1 (13/11); (b) **kết quả chạy thật ngày 16/11** của `analyze_tail_overlap.py` và `preprocess.py` trên 5 file raw đã khớp SHA-256 (`outputs/real_run_provenance.md`). Preprocess độc lập cho đúng số của B3 (17.558.347 đọc, 17.558.346 hợp lệ, 1 lỗi).

## Phát hiện chính

**Cả 4 file CSV chứa cùng một đoạn 891.068 dòng (khoảng 8 phút) giống hệt nhau, toàn nhãn R (normal).** Đoạn này nằm sau khoảng gap duy nhất của mỗi file. Mọi bản ghi attack đều nằm trước gap. Hệ quả: rò rỉ dữ liệu nếu chia theo file hoặc theo dòng, lớp normal bị phình, và tỷ lệ attack thực của phần dữ liệu riêng từng file cao hơn số báo cáo trước đây.

## 1. Phân phối nhãn

![Phân phối nhãn](../outputs/eda_real/figures/label_distribution.png)

- Theo số thô: attack (Flag T) chiếm 12,81% đến 16,03% mỗi file CSV; tổng 2.331.517 bản ghi.
- `normal_run_data.txt` đóng góp 988.871 bản ghi normal, nhưng là **nhãn suy ra từ tên file**, không phải Flag quan sát.
- Mỗi file CSV chỉ chứa một loại tấn công (DoS, Fuzzy, gear, RPM).

![Thành phần mỗi file](../outputs/eda_real/figures/label_composition.png)

Khi tách đoạn đuôi, tỷ lệ attack của phần trước gap là 21,17% (DoS), 16,69% (Fuzzy), 16,81% (gear), 17,55% (RPM). Nếu đoạn đuôi chỉ tính một lần, 4 file CSV còn 13.896.271 dòng (attack 16,78%, thay vì 14,07%); cùng normal TXT còn 14.885.142 dòng (attack 15,66%, thay vì 13,28%). Vẫn là bất cân bằng lớp, nhưng nhẹ hơn mức đã báo cáo.

## 2. Phân phối DLC

![Phân phối DLC](../outputs/eda_real/figures/dlc_distribution.png)

- DLC không cố định 8: có 2, 5, 6, 8. DLC 6 chỉ xuất hiện 3 lần (Fuzzy), nên cần có trong test parser.
- Mọi bản ghi hợp lệ có số byte data khớp DLC; pipeline phải parse theo DLC (`preprocess.py` để trống byte thiếu).
- Các số DLC trong bảng này là số thô, tính cả đoạn đuôi trùng.

## 3. CAN ID và nhãn

![CAN ID đặc trưng](../outputs/eda_real/figures/attack_id_vs_normal.png)

- DoS: ID `0000` có 587.521 bản ghi, bằng đúng số nhãn T (theo B1), nên ID gần như quyết định nhãn.
- gear: ID `043f` có 597.252 T và 207.289 R. RPM: ID `0316` có 654.897 T và 216.334 R. Hai ID này xuất hiện ở cả hai lớp.
- Fuzzy có 2.048 CAN ID khác nhau (các file khác 26 đến 27), phù hợp với việc tấn công dùng ID ngẫu nhiên. Bảng top-20 của B3 chỉ liệt kê ID của lớp normal; chưa có bảng ID của lớp attack Fuzzy.
- Hệ quả: feature chứa CAN ID thô dễ khiến mô hình học "tên tấn công theo ID" thay vì hành vi xâm nhập, nhất là với DoS.

## 4. Lỗi bản ghi

| Loại | Số lượng | Chi tiết |
|---|---:|---|
| Malformed | 1 | `normal_run_data.txt`, dòng 988872, `invalid_normal_format`; nội dung `Timestamp: 1479121941.287013` (dòng cuối bị cụt). Đã log, loại, không sửa |
| Timestamp giảm | 0 | cả 5 file (B3 và `preprocess.py`) |
| Timestamp trùng liền kề | 0 | cả 5 file (B3) |
| Timestamp gap > 1 giây | 4 | 1 mỗi file CSV (phần 5) |
| Payload không khớp DLC, byte sai, Flag sai | 0 | không có ngoài 1 dòng malformed ở trên |

Tỷ lệ hợp lệ 99,999994%. Mã lỗi và quy tắc: phần 4 của data specification.

## 5. Gap và đoạn đuôi dùng chung

![Vị trí gap](../outputs/eda_real/figures/gap_segments.png)

| Kết quả đo (16/11) | Giá trị |
|---|---|
| Số dòng đoạn đuôi | 891.068 ở cả 4 file |
| Khoảng timestamp | `1478200727.419470` đến `1478201209.058944` (481,64 giây) |
| Dòng giống hệt giữa 4 file | 891.068/891.068, 0 khác biệt |
| Flag trong đoạn đuôi | 100% R (T = 0) ở cả 4 file |
| Quan hệ với normal TXT | 0 timestamp trùng; normal TXT nằm sau đoạn đuôi khoảng 920.226 giây (10,65 ngày) |

Thời lượng sau khi trừ gap và đoạn đuôi (số suy ra, sai số ±0,1 phút): khoảng 32,5 đến 41,1 phút, gần mô tả 30 đến 40 phút của tác giả.

| File | Thời lượng thô (phút) | Trừ gap (phút) | Trước gap, xấp xỉ (phút) |
|---|---:|---:|---:|
| DoS | 47,2 | 46,8 | 38,8 |
| Fuzzy | 91,5 | 49,2 | 41,1 |
| gear | 133,7 | 40,6 | 32,5 |
| RPM | 169,7 | 40,6 | 32,6 |

**Chưa biết:** vì sao đoạn đuôi được nối vào cả 4 file; phần trước gap giữa các file có trùng nhau không (chưa kiểm); quan hệ với khoảng trống cuối đợt tấn công mà poster ORNL nhắc tới (chưa đối chiếu).

## 6. Khuyến nghị tạm thời (chưa chốt, cần mentor)

1. Giữ nguyên dữ liệu thô. Trong dataset huấn luyện, dùng **một** bản đoạn đuôi (hoặc loại hẳn); không để đoạn đuôi nằm ở cả train và test. Cột `segment_id = 1` trong output của `preprocess.py` xác định đúng đoạn này ở 4 file CSV.
2. Không chia ngẫu nhiên từng dòng; ghi rõ cách chia theo thời gian hoặc theo đoạn.
3. Báo cáo metric cả khi có và không có đoạn đuôi, để đo mức ảnh hưởng.
4. Tách báo cáo nhãn quan sát và nhãn suy ra; normal TXT không dùng làm bằng chứng hiệu năng phát hiện tấn công.
5. Thử nghiệm đầu tiên nên có một biến thể không dùng CAN ID thô để đo mức phụ thuộc vào ID.

## 7. Giới hạn của báo cáo

Chưa có reviewer xác nhận. Số của B3 và B1 chưa được chạy lại bằng một script độc lập ngoài `preprocess.py`; chỉ khớp tổng và nhãn. Phần trước gap giữa các file chưa kiểm trùng. Bảng top CAN ID của B3 chỉ liệt kê 20 ID mỗi file. Nhãn normal TXT là nhãn suy ra. `tail_overlap.json` đầy đủ không có trong repo (chỉ `report.md` và `tail_summary.csv`).
