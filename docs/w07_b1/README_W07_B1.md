# SGOD-P2-W07-B1 — Chốt partition dataset và số liệu node dùng trong demo

Owner B1 · Reviewer B2 · REQ-05 · `manifest_version = w07-1.0.0-rc1` · sinh ngày 20/12/2026
**Trạng thái: RELEASE CANDIDATE — chưa FROZEN.** Chờ A3 xác nhận (mục 2) và nhóm chốt trước feature freeze 25/12.

## 1. Đề xuất chốt cho demo (K=5, seed 42, train sau split purged temporal 70/15/15, gap 1%, shared_tail=exclude)
| Vai trò | Kịch bản | Lý do |
|---|---|---|
| Đối chứng (LOCKED, CFG-A) | `iid_K5_seed42` | 5 node ≈ 1.955.482 dòng, mỗi node 16,98% attack, trọng số FedAvg 0,200 |
| **Chính (đề xuất)** | `label_K5_a0.5_nsiid_seed42` | Non-IID theo nhãn α=0,5, kích thước node gần đều (1,78–2,33 triệu), node 4 thiếu hẳn lớp `rpm` và chỉ có 153 mẫu `fuzzy` |
| Biến thể (nếu đủ giờ) | `label_K5_a0.5_seed42` | Dirichlet thuần: node lệch cỡ 6× (node 5 = 46,6% trọng số FedAvg), node 1 có 86,1% attack |

Bảng số liệu từng node: `results/w07_b1/demo_node_table.md` (CSV cùng thư mục), biểu đồ `demo_node_chart.png`, manifest `partition_manifest.json` (hash config, hash client_*.npy, hash export X/y/metadata, hash val/test toàn cục). Val 1.912.480 · test 2.027.224 (dùng chung mọi kịch bản; test khóa đến cuối).
Đánh số: node N (1–5) = `client_(N-1).npy`; `client_id` giữ đúng tên runner W06 (`iid-0X`, `label-0X`), dùng `scenario_client_id` khi cần duy nhất giữa hai kịch bản `label`.

## 2. Quyết định còn mở (cần người xác nhận — không tự chốt)
1. **A3:** "Dirichlet α=0,5" là `nsiid` (normal chia đều) hay thuần? Config W06 đang ghi nsiid là PROPOSED_PRIMARY.
2. **A3/A2:** scaler `fixed_protocol_scaling` (A3) khác `train_only_standard_scaler` (checkpoint A2).
3. **Full hay thu nhỏ:** FL đủ dữ liệu ước ~7 giờ/50 round/run trên 1 CPU; bản thu nhỏ (2% train/10% val) chạy 1–2 phút/run. Đề xuất: demo bằng bản thu nhỏ có nhãn SCALED, chạy đủ dữ liệu ít nhất 1 seed cho IID và nsiid nếu có máy.
4. **Số máy/container thật** dùng ở buổi demo 26–27/12 (xác nhận bằng Docker smoke, mục 5).
Khi có xác nhận: đổi `status` thành `FROZEN <ngày>`, điền `--source-commit`, chạy lại `w07_b1_build_manifest.py` và `w07_b1_verify.py`.

## 3. Tái lập
```bash
# từ gốc repo (nhánh P2-W05-B1-client-stats + bundle W06-B1), Python ≥ 3.11
python scripts/w07_b1_build_manifest.py --out results/w07_b1 [--source-commit <sha>]
python scripts/w07_b1_verify.py [--partitions-dir data/partitions/v1] [--raw-dir <SGOD-B1-raw-data>]   # exit 0 = đạt
# dựng lại partition từ raw (~30 s + ~4 s/kịch bản), xem README_partition.md:
python -m src.partition.build_index --raw-dir <raw> --repo-root . --out data/partitions/_cache/index.npz
python -m src.partition.partition_data --config configs/partition_config.json --output data/partitions/v1 --summary-dir results/partition/v1
```

## 4. Bằng chứng đã có (20/12/2026, sandbox 1 CPU)
- Raw: `SHA256SUMS` 6/6 khớp.
- Dựng lại chỉ mục + partition từ raw: tổng train 9.777.415 dòng; **8/8 `checksums.sha256` trùng bản đã commit** (`logs/w07_b1_partition_rebuild.txt`).
- `w07_b1_verify.py`: **40/40** kiểm tra đạt, gồm tính lại hash client_*.npy và kiểm chéo với `client_summary.csv` (W05-B1), `class_distribution_per_node.csv` (W06-B2), `expected_num_samples.json` (`results/w07_b1/verify_log.txt`).
- Test: toàn bộ `tests/` — xem `logs/w07_b1_test_results.txt`.
- Chạy lại `w07_b1_build_manifest.py` cho ra kết quả giống hệt bản draft về số liệu (chỉ thêm trường mới).
- FL thật trên bản thu nhỏ (SCALED, 12 run = 4 kịch bản × 3 seed, 5/5 client được chấp nhận mọi round): macro-F1 val tại round tốt nhất IID 0,9869 ± 0,0014 · nsiid α=0,5 0,9817 ± 0,0015 · Dirichlet thuần α=0,5 0,9838 ± 0,0017; mốc round 0 (checkpoint A2) 0,9538. **Không phải kết quả chính thức**; chi tiết và giới hạn: `docs/w06/PRELIM_RESULTS_SCALED.md`.

## 5. Trạng thái checklist và blocker (ghi nhận trung thực)
**Đã đạt**
- [x] **Docker smoke (đạt, chạy bằng lệnh tương đương — chưa chạy `scripts/w06_docker_smoke.sh`)**, 21/12/2026, người chạy: Hiệp (B1), OS: Microsoft Windows [Version 10.0.26300.10251], Docker 29.9.3 (Docker Desktop), image `sgod-w06-fl:1.0.0` (python:3.11-slim, torch 2.6.0 CPU). `docker compose run ... --scenario iid_K5_seed42 --scaled-subsample --rounds 3`: macro-F1 round 0–3 = 0,9538 / 0,9682 / 0,9710 / 0,9738, trong ngưỡng ±0,003; so với Colab (Python 3.13, torch 2.14.1) lệch tối đa ≈0,0014. Bằng chứng: `img/docker_version_and_build.png`, `img/docker_smoke_compose_run_4rounds.png`, `logs/w07_b1_docker_smoke_check.txt`. Lưu ý: bốn số tham chiếu trùng kết quả Docker nên độ lệch 0 chỉ là kiểm tra nhất quán; bằng chứng tái lập độc lập là phép so với Colab.
- [x] **FL bản thu nhỏ SCALED, seed 42** (IID và nsiid) chạy trên Colab: `img/colab_*.png`. Đây **không** phải máy demo và **không** phải dữ liệu đủ.

**Chưa đạt**
- [ ] **Chạy SCALED trên máy demo + ảnh chụp trên máy demo** (26–27/12; bắt buộc).
- [ ] **Chạy đủ dữ liệu (full), 1 seed 42 cho IID và nsiid** (tùy chọn nếu có máy; ước ~7 giờ/50 round/run trên 1 CPU, cần khởi chạy trước 25/12). Kết quả full chỉ ghi "1 seed, không kết luận thống kê".
- [ ] Chạy thử `scripts/w06_docker_smoke.sh` trên máy có bash (tùy chọn; nếu chạy được thì bỏ chữ "lệnh tương đương" ở trên).
- [ ] `--final-test`, `--init random`, profile 22f chưa chạy thử.
- [ ] Metric weighted_f1/precision/AUC/AP cần evaluator A3.
- [ ] **Reviewer B2 xác nhận** (không tick hộ). Checklist: `docs/w06/REVIEW_CHECKLISTS.md` + thêm: `w07_b1_verify.py` exit 0; node table khớp `client_summary.csv`; status manifest đúng thực tế.
- Chính sách seed: demo và run full dùng 1 seed (42); so sánh giữa kịch bản dùng số 3 seed SCALED; không kết luận nsiid hơn/kém Dirichlet thuần (chênh ~0,002 ≈ 1,3σ).
- Giới hạn dữ liệu: client là mô phỏng trên một chiếc xe; `time` gần IID về nhãn; α=0,1 gần suy biến; một partition seed 42 (3 seed chỉ đổi thứ tự huấn luyện).
