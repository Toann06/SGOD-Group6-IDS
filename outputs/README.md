# outputs/

| Thư mục / file | Nội dung | Nguồn | Trạng thái |
|---|---|---|---|
| `tail_overlap/` | `report.md`, `tables/tail_summary.csv`: kết quả kiểm đoạn đuôi sau gap | **Chạy thật 16/11** trên 5 file raw (xem `real_run_provenance.md`) | Đã có |
| `preprocess_real/` | `preprocess_summary.json`, `errors.csv` của `preprocess.py` trên 5 file raw | **Chạy thật 16/11** | Đã có |
| `eda_real/tables/` | Bảng tổng hợp theo file, dedup, DLC dạng rộng, CAN ID đặc trưng | `scripts/build_eda_outputs.py` từ `inputs/` (số thật của B3, B1 và lần chạy 16/11) | Đã có |
| `eda_real/figures/` | 5 biểu đồ PNG: nhãn, thành phần nhãn, DLC, vị trí gap, CAN ID tấn công | Như trên | Đã có |
| `preprocess_fixture/` | Kết quả chạy `preprocess.py` trên fixture `tests/fixtures/raw` | Fixture tổng hợp, **không phải dữ liệu HCRL** | Chỉ minh họa định dạng |
| `real_run_provenance.md` | Nguồn gốc và giới hạn của các file chạy thật | | Đã có |

Ghi chú:
- Cột `derived_*` trong `eda_summary_by_file.csv` là số suy ra từ số đo: `derived_tail_rows = records - gap_line + 1` (được script kiểm bằng đúng `tail_T + tail_R` đo thật); `derived_pre_gap_attack_pct = attack / pre_gap_rows` (đúng vì đoạn đuôi đo được 0 nhãn T); `derived_pre_gap_min_approx = duration_min_b1 - gap/60 - 8.03` (thời lượng B1 làm tròn 0,1 phút).
- `dedup_totals.csv` chỉ bỏ 3 trong 4 bản sao của đoạn đuôi; các trùng lặp khác (nếu có) chưa được đo.
- Giá trị `as_normal_R` của DoS ID `0000` bằng 0 lấy từ ghi chú của B1, không phải từ bảng top-20.
- File `*.normalized.csv` đầy đủ (~1,7 GB) không commit (`.gitignore`).
