# W04-B1: Partition train data cho nhiều client

Phiên bản 1.0.0. Mã nguồn: `src/partition/`. Test: `tests/test_partition.py` (47 test). Giả định: `docs/PARTITION_ASSUMPTIONS.md`.

## Chạy (từ thư mục gốc repo, Python ≥ 3.10; cần `numpy`, `pandas`, `matplotlib`, `pytest`)

```powershell
# 1) Dựng chỉ mục từ raw (dùng lại thuật toán split của B2, ~30 s)
$env:SGOD_RAW="D:\SGOD\SGOD-B1-raw-data"
python -m src.partition.build_index --raw-dir $env:SGOD_RAW --repo-root . --out data/partitions/_cache/index.npz

# 2) Chia client: tất cả kịch bản trong config (~4 s/kịch bản)
python -m src.partition.partition_data --config configs/partition_config.json `
    --output data/partitions/v1 --summary-dir results/partition/v1 --log-file logs/partition_run.log

#    hoặc một kịch bản
python -m src.partition.partition_data --mode label --alpha 0.5 --normal-split iid --num_clients 5 --seed 42

# 3) Báo cáo + biểu đồ
python -m src.partition.report_partitions --partitions results/partition/v1 --out reports

# 4) Test
python -m pytest tests/test_partition.py -v
```

Tùy chọn `partition_data`: `--mode iid|label|time`, `--num_clients K` (≥ 2), `--alpha` (>0, mode label), `--normal-split dirichlet|iid`,
`--seed`, `--min-per-client`, `--min-attack`, `--dry-run` (tính và kiểm tra, không ghi file).
Mã thoát: `0` ok · `2` cấu hình/đầu vào sai · `3` kiểm tra toàn vẹn thất bại.

## Đầu ra
| File | Commit? | Nội dung |
|---|---|---|
| `data/partitions/v1/<scenario>/client_<i>.npy` | **Không** (data/ bị gitignore, ~600 MB cho 8 kịch bản) | khóa int64 đã sắp xếp `(source_id<<32)\|source_line` |
| `results/partition/v1/<scenario>/partition_map.json, partition_stats.csv, checksums.sha256` | Có | tham số, số dòng theo client/lớp/nguồn, hash, kết quả kiểm tra |
| `reports/partition_stats.csv`, `reports/partition_label_dist.png` | Có | tổng hợp mọi kịch bản |
| `logs/*.log` | Có | log dựng chỉ mục, chạy partition, test, demo lỗi |

Đọc partition (cho B3/C1): xem `src/partition/client_io.py`
```python
from src.partition.client_io import load_client_keys, decode_keys
keys = load_client_keys("data/partitions/v1/label_K5_a0.5_nsiid_seed42", 0)
source_ids, lines = decode_keys(keys)   # source_id: thứ tự trong partition_map.json['sources']
```

## Checklist cho reviewer B2
- [ ] `pytest tests/test_partition.py` đạt toàn bộ (log mẫu: `logs/test_results.txt`).
- [ ] `partition_map.json`: `checks.pairwise_disjoint`, `union_equals_train` đều `true`; `rows_in_non_train_splits = 0`.
- [ ] `sum(clients.rows) == train_rows == 9,777,415`; chạy lại cùng seed cho `checksums.sha256` giống nhau.
- [ ] Đối chiếu `input_index` với split của B2 (cùng thuật toán, seed 42, `exclude`); xem mục 4.5 của `PARTITION_ASSUMPTIONS.md`.
- [ ] Đọc blocker ở mục 5 và xác nhận/phản hồi từng giả định.
