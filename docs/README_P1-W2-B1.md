# SGOD-P1-W02-B1: Hoàn thiện EDA dữ liệu thật (REQ-02)

Trạng thái: **v0.4 (16/11/2026)**: đã chạy thật script đoạn đuôi và preprocess trên 5 file raw; còn chờ reviewer B2 xác nhận và mentor chốt D1 đến D7: đã có docs, outputs, scripts (kể cả preprocessing), tests; còn thiếu chạy 2 script trên raw (đoạn đuôi, preprocess toàn bộ). Chưa có reviewer xác nhận (reviewer đề xuất: B2).

## Cấu trúc
```
docs/data_specification_v0.2.md   Đặc tả: schema, nhãn, lỗi bản ghi, gap, quyết định chưa chốt
docs/eda_report_v0.2.md           Báo cáo EDA (nhãn, DLC, CAN ID, lỗi, gap, đoạn đuôi) + biểu đồ
outputs/                          Kết quả chạy thật (tail_overlap, preprocess_real), bảng/biểu đồ eda_real; outputs/README.md nêu nguồn từng file
inputs/                           Bảng nhỏ của B1/B3 dùng làm nguồn (không có dữ liệu raw)
scripts/can_parser.py             Parser dùng chung theo schema v1 + contract B3
scripts/build_eda_outputs.py      Sinh bảng/biểu đồ từ inputs/ (không cần raw)
scripts/analyze_tail_overlap.py   Kiểm giả thuyết đoạn đuôi (cần raw)
scripts/preprocess.py             Chuẩn hóa 5 file raw -> schema v1 + label_provenance + segment_id; log lỗi; KHÔNG cắt gap
tests/                            14 test (fixture tổng hợp tests/fixtures/raw, không phải dữ liệu HCRL)
```

## Kết quả chính (đã đo ngày 16/11)
- Cả 4 file CSV có cùng một đoạn 891.068 dòng (≈8 phút) **giống hệt nhau** sau khoảng gap, toàn Flag R. Mọi attack nằm trước gap.
- Chia theo file/dòng sẽ rò rỉ; gộp 4 file đếm đoạn này 4 lần. Bỏ 3 bản sao: attack 13,28% thành 15,66% (cả normal TXT).
- `preprocess.py` cho 17.558.347 dòng đọc, 17.558.346 ghi, 1 lỗi (`normal_run_data.txt` dòng 988872), khớp B3.

## Chạy test và sinh output
    python -m unittest discover -s tests -v          # 14 test (13 nếu không có pandas: dùng tests.test_tail_overlap tests.test_preprocess)
    python scripts/build_eda_outputs.py              # cần pandas, matplotlib; không cần raw

## Chạy trên dữ liệu thật (Python 3.10+, hai script này không cần thư viện ngoài)
    python scripts/analyze_tail_overlap.py --data-dir <5 file raw> --output-dir outputs/tail_overlap
    python scripts/preprocess.py --data-dir <5 file raw> --output-dir <NGOÀI repo> --gap-seconds 1

Đối chiếu SHA-256 của 5 file với `docs/data_specification_v0.2.md` (mục 1) trước khi chạy. Script chỉ đọc file gốc. `preprocess.py` ghi khoảng 1,7 GB (không commit).

## Việc tiếp theo
1. Gửi reviewer B2 xác nhận; điền link bàn giao, reviewer, ngày duyệt.
2. Mentor chốt D1 đến D7 (xem `docs/data_specification_v0.2.md`, mục 9), đặc biệt D3: xử lý đoạn đuôi dùng chung.
3. (Chưa làm) kiểm trùng lặp giữa phần trước gap của các file; bảng CAN ID của lớp attack Fuzzy.

## Blocker / chờ mentor chốt
License HCRL (có công ty SGOD), dataset chính/dự phòng, cách chia client FL, xử lý 4 gap, binary/multiclass.
