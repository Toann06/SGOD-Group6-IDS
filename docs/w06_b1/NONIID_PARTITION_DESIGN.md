# SGOD-P2-W06-B1 — Thiết kế data partition Non-IID & mô tả cách phân chia

Phiên bản 1.1.0-proposed · Owner B1 · Reviewer B2 · REQ-05 · seed 42 · K = 5
Kế thừa W04-B1 (partition) và W05-B1 (client stats); **không đổi thuật toán/seed**.

## 1. Phạm vi và nguyên tắc
- Split-first: dùng purged temporal split của B2 (70/15/15, gap 1%, shared_tail = exclude), sau đó **chỉ chia tập train** (9,777,415 dòng) cho K client. Val/test toàn cục không chạm vào client nào (kiểm tra tự động mỗi lần chạy).
- Chỉ lưu chỉ mục `(source_file, source_line)` dạng khóa int64 đã sắp xếp; không lưu payload.
- Client là **mô phỏng** (HCRL Car-Hacking là một xe, không có ranh giới client tự nhiên).

## 2. Cách phân chia
| Kiểu | Cách xây | Điều khiển độ lệch |
|---|---|---|
| IID | Xáo trộn theo seed, chia vòng tròn trong từng lớp | không |
| Label skew (Dirichlet) | Mỗi lớp c ∈ {normal, dos, fuzzy, gear, rpm} chia cho K client theo tỉ lệ p_c ~ Dir(α·1); bốc lại tới khi mỗi client ≥ 10,000 dòng và ≥ 1,000 dòng attack | α nhỏ → lệch mạnh |
| Label skew `nsiid` | Như trên nhưng lớp normal (83% train) chia đều; chỉ 4 lớp tấn công lệch | α; kích thước client gần đều |
| Time | Mỗi nguồn cắt K đoạn liên tục, gán cho client theo offset ngẫu nhiên có seed | drift theo thời gian |

Lý do có `nsiid`: normal chiếm 83% nên Dirichlet thuần làm kích thước client lệch cực lớn (xem bảng), làm FedAvg (trọng số n_k) bị chi phối bởi một client và trộn lẫn hai nguồn khác biệt (lệch nhãn và lệch cỡ).

## 3. So sánh kịch bản (từ `results/w06_b1/scenario_comparison.csv`)
| Kịch bản | Vai trò | n_k min–max | max/min | tỉ lệ attack | mean TV | client thiếu ≥1 lớp tấn công |
|---|---|---|---|---|---|---|
| iid | reference | 1.955M–1.955M | 1.00 | 0.170–0.170 | 0.000 | 0 |
| time | drift | 1.955M–1.955M | 1.00 | 0.162–0.178 | 0.008 | 0 |
| label α=1.0 nsiid | nhẹ | 1.86M–2.08M | 1.12 | 0.126–0.221 | 0.055 | 0 |
| **label α=0.5 nsiid** | **primary đề xuất** | 1.78M–2.33M | 1.30 | 0.089–0.302 | 0.086 | 1 |
| label α=0.1 nsiid | stress | 1.63M–2.65M | 1.62 | 0.006–0.388 | 0.155 | 3 |
| label α=1.0 thuần | ablation | 0.51M–6.34M | 12.5 | 0.060–0.647 | 0.230 | 0 |
| label α=0.5 thuần | biến thể sát nghĩa "Dirichlet" | 0.75M–4.55M | 6.06 | 0.050–0.861 | 0.219 | 1 |
| label α=0.1 thuần | stress cực đoan | 0.02M–6.95M | 347.6 | 0.006–1.000 | 0.474 | 3 |

Biểu đồ: `results/w06_b1/class_mix_by_client.png`, `results/w06_b1/client_sizes.png`.

## 4. Kịch bản dùng cho thí nghiệm FL
Config A3 (`configs/w04_a3/experiment_config.json`, LOCKED 08/12) đã khóa: K=5, **IID + Dirichlet α=0.5**, partition chỉ trên train sau split toàn cục (DEC-004).
- **CFG-A_IID:** `iid_K5_seed42` (LOCKED).
- **CFG-A_NON_IID_ALPHA05:** `label_K5_a0.5_nsiid_seed42` là bản **đề xuất chính** (liền mạch với W05-B3; client cùng cỡ, khác nhau ở loại tấn công). Config A3 chưa nói rõ normal chia đều (nsiid) hay Dirichlet thuần, nên cần A3 xác nhận; bản thuần `label_K5_a0.5_seed42` đã được export và có checksum để chạy song song.
- **Stress:** `label_K5_a0.1_nsiid_seed42`. **Tùy chọn:** `time_K5_seed42`. Các bản còn lại chỉ để ablation.
- Config: `configs/w06/experiment_config_w06.json`.

## 5. Giới hạn đã biết
1. `time` gần như IID về nhãn (mean TV 0.008); chỉ tạo drift theo thời gian, không phải label skew. Chưa tách theo `segment_id`, có thể vắt qua khoảng trống timestamp (Fuzzy 2,539 s, DoS 22 s).
2. α=0.1 gần suy biến: có client gần như không có attack hoặc chỉ có attack (bản thuần). Chỉ dùng làm stress test.
3. Mỗi loại tấn công nằm trong đúng một file nguồn nên skew nhãn cũng là skew nguồn.
4. IID là IID theo lớp, không bảo toàn thứ tự thời gian; mô hình dùng cửa sổ temporal phải dựng cửa sổ trước khi chia (chưa quyết định).
5. Một xe, K = 5 là giả định; kết luận không khái quát cho nhiều xe thật.
6. Split của B2 theo tỉ lệ thời gian nên số dòng lệch 70/15/15 (Fuzzy 73.6/11.5/13.3). Loại shared tail bỏ ≈20% dữ liệu.

## 6. Trạng thái quyết định / blocker
| ID | Nội dung | Trạng thái |
|---|---|---|
| DEC-002, 003, 004, 005, 007, 008 | shared_tail=exclude, multiclass 5 lớp, K=5 + IID/Dirichlet α=0.5, 70/15/15 gap 1%, hcrl_frame_18 | **LOCKED** trong config A3 (08/12). Một số báo cáo A1 cũ hơn (05/12) vẫn ghi "pending" — lấy config A3 làm chuẩn |
| Mở | nsiid hay Dirichlet thuần cho "α=0.5" | chờ A3 xác nhận (cả hai đã có dữ liệu + checksum) |
| Mở | scaler: A3 ghi `fixed_protocol_scaling`, checkpoint A2 dùng `train_only_standard_scaler` | cần A2/A3 xác nhận |
| Chưa có | log FL / bảng so sánh model thật | cần chạy runner W06 (xem `docs/w06/README_START_HERE.md`) |

## 7. Tái lập (đã kiểm chứng ngày 20/12/2026)
```bash
export SGOD_RAW=<thư mục raw>            # đã kiểm SHA256SUMS: 6/6 OK
python -m src.partition.build_index --raw-dir $SGOD_RAW --repo-root . --out data/partitions/_cache/index.npz
python -m src.partition.partition_data --config configs/partition_config.json \
  --output data/partitions/v1 --summary-dir results/partition/v1 --log-file logs/partition_run.log
python scripts/w06_b1_make_report.py
python -m pytest tests/test_partition.py tests/test_client_train_stats.py -q   # 54 passed
```
Kết quả: 8/8 kịch bản cho `checksums.sha256` **trùng** bản đã commit ở W04; tổng client = 9,777,415 = train; pairwise disjoint = true.
