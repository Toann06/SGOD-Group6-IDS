# W06 — Gói hỗ trợ B2 (class distribution, IID/Non-IID) và B3 (nhiều round FL, metrics theo client/round)

Phiên bản `w06-1.0.0` · do B1 chuẩn bị ngày 20/12/2026 · K=5, seed 42 · REQ-05
Mục tiêu: B2/B3 làm tiếp được mà **không cần hỏi lại B1**. Đọc hết file này (10 phút), sau đó theo `RUNBOOK_W06.md`.

## 0. Kiểm tra môi trường trong 15 phút (không cần raw)
1. **Python 3.11+** (bắt buộc: `models/w04_a2` dùng `datetime.UTC`; 3.10 sẽ lỗi import) và `torch` CPU (đã kiểm với 2.6.0), `numpy pandas scikit-learn matplotlib`.
2. Giải nén `W06_scaled_subsample_data.zip` (gói Drive, 13 MB) vào `$SCALED`.
3. `python scripts/w06_run_fl_rounds.py --scenario iid_K5_seed42 --export-root $SCALED --scaled-subsample --rounds 3 --out-dir outputs/w06/check`
   Kết quả phải xấp xỉ (±0,003): macro-F1 val round 0/1/2/3 = **0,9538 / 0,9682 / 0,9710 / 0,9738**. Đúng ⇒ môi trường, code và dữ liệu thu nhỏ chạy chuẩn. Kết quả sơ bộ 12 run: `docs/w06/PRELIM_RESULTS_SCALED.md`.

## 1. Trong gói có gì
| Thành phần | Đường dẫn | Ai dùng |
|---|---|---|
| Config thực nghiệm dùng chung (LOCKED/PROPOSED tách bạch) | `configs/w06/experiment_config_w06.json` | B2, B3 |
| Code partition + export client + **export val/test toàn cục** | `src/partition/*`, `src/partition/export_global_eval.py` | B2, B3 |
| Dựng `frames.csv` theo từng nguồn (chạy được khi giới hạn 5 phút/lệnh) | `scripts/w06_build_frames.py` | B3 |
| Kiểm chứng export: checksum + phân bố lớp từng node | `scripts/w06_verify_export.py`, `scripts/w06_check_loader_contract.py` | B2, B3 |
| **Checksum dữ liệu thật** (5 kịch bản + val/test + frames.csv) | `results/w06_b1/manifests/*.json` | B2, B3 |
| Kiểm tra class distribution mỗi node (bảng, JSON, heatmap) | `scripts/w06_class_distribution_check.py` → `results/w06_b2/` | **B2** |
| Runner nhiều round + log client/round + early stopping (**đã chạy thật** trên bản thu nhỏ) | `scripts/w06_run_fl_rounds.py`, `src/w06/*` | **B3**, B2 |
| Tạo bản thu nhỏ dữ liệu + **kết quả FL sơ bộ 12 run (SCALED)** | `scripts/w06_make_subsample.py`, `docs/w06/PRELIM_RESULTS_SCALED.md`, `results/w06_prelim_scaled/` | B2, B3 |
| Tổng hợp log → bảng so sánh + biểu đồ | `scripts/w06_summarize_fl.py` | B2, B3 |
| Sinh log giả (nhãn MOCK) để thử bộ tổng hợp; ảnh mẫu nằm trong gói Drive, không commit | `scripts/w06_make_mock_logs.py` | B2, B3 |
| Docker (chưa build được ở B1) + script xác nhận có số đối chiếu | `infrastructure/Dockerfile.w06`, `compose.w06.yaml`, `scripts/w06_docker_smoke.sh` | B3 |
| Thiết kế partition, so sánh 8 kịch bản | `docs/w06_b1/NONIID_PARTITION_DESIGN.md` | tất cả |

**Không có trong gói:** dữ liệu raw và các file `X.npy` (mỗi kịch bản ~1,4 GB). Chúng tái tạo được **chính xác từng byte** từ raw (xem manifests), tổng ~10 phút trên 1 CPU.

## 2. Giá trị đã khóa (không tự đổi) — nguồn `configs/w04_a3/experiment_config.json`, 08/12
K=5; IID + Dirichlet α=0.5; partition chỉ train sau split toàn cục purged temporal 70/15/15, gap 1%, shared_tail=exclude; multiclass 5 lớp; hcrl_frame_18; MLP LayerNorm [128,64]; FedAvg theo n_k; **50 round, 1 local epoch, early stopping patience 5, chọn checkpoint theo macro-F1 (hòa: val_loss), seeds 42/43/44**; test bị khóa đến cuối.
Đề xuất (PROPOSED, chờ chốt 22/12): batch 512, lr 1e-3, min_fit_clients 2, checkpoint 23f, W0 = checkpoint A2.

## 3. Dữ liệu và số liệu kỳ vọng để tự kiểm
Layout: `EXPORT/<scenario>/client_i/train/{X.npy (float32 N×18), y.npy (int64), metadata.csv, report.json}` và `EXPORT/global/{val,test}/…` (cùng layout). Loader B3 `load_b1_client_stream` đọc được trực tiếp (đã kiểm hợp đồng).
- Train 9,777,415 dòng; **val 1,912,480; test 2,027,224** (giống nhau cho mọi kịch bản). Tỉ lệ attack: train 17,0%, val 16,4%, test 15,4%.
- IID: 5 client ≈ 1,955,482 dòng, mỗi client 16,98% attack.
- nsiid α=0.5 (n_k): 2,325,412 / 1,964,598 / 1,782,338 / 1,852,856 / 1,852,211.
- Dirichlet thuần α=0.5 (n_k): 815,593 / 2,593,673 / 750,815 / 1,065,463 / 4,551,871 (client 5 chiếm 46,5% trọng số FedAvg).
- Mỗi lần export phải ra `ALL OK` ở `w06_verify_export.py` (so với `client_summary.csv` và manifest đã commit).

## 4. Việc của từng người
**B2 — class distribution + IID/Non-IID**
1. Chạy `python scripts/w06_class_distribution_check.py` (không cần raw): đã sinh sẵn `results/w06_b2/` (5 kịch bản × 5 node: số lượng, tỉ lệ, TV/JS so với toàn cục, effective classes, lớp thiếu). Kết quả hiện tại: ALL PASSED.
2. Tự xác nhận trên dữ liệu export của bạn: `w06_verify_export.py` cho từng kịch bản.
3. Thực nghiệm IID vs Non-IID: chạy runner (mục 5) cho `iid_K5_seed42` và `label_K5_a0.5_nsiid_seed42` (+ biến thể thuần nếu đủ giờ), cùng seed/config, rồi `w06_summarize_fl.py` → bảng + biểu đồ.
4. Điểm đáng nêu trong báo cáo: Non-IID nsiid α=0.5 có 1 node thiếu hẳn lớp rpm (node 4); node 4 chỉ có 153 mẫu fuzzy; `time` gần như IID về nhãn.

**B3 — nhiều round, metrics theo client/round**
1. Dựng dữ liệu (RUNBOOK mục A), kiểm chứng ra `ALL OK`.
2. Smoke: `--rounds 2 --max-train-batches 5 --eval-max-rows 50000` (kết quả gắn `smoke:true`, không dùng làm chính thức).
3. Chạy đầy đủ theo config (50 round, patience 5) cho từng kịch bản × seed 42/43/44.
4. Log nằm ở `round_metrics.csv` (theo round) và `client_round_metrics.csv` (theo client/round: n_k, weight_fraction, train_loss, accepted, payload, sha256, giây; thêm `local_val_*` nếu `--eval-clients`).

## 5. Lệnh chạy 1 kịch bản
```bash
python scripts/w06_run_fl_rounds.py --scenario label_K5_a0.5_nsiid_seed42 --export-root /path/EXPORT \
  --out-dir outputs/w06/label_a0.5_nsiid_s42 --seed 42 --final-test   # thêm --eval-clients nếu cần client drift
python scripts/w06_summarize_fl.py outputs/w06/iid_s42 outputs/w06/label_a0.5_nsiid_s42 --out results/w06_summary
```

## 6. Những điều phải biết (đã kiểm tra trong code)
1. `run_fl_e2e_round` (bridge W05) **tạo FLServer mới mỗi lần gọi** nên không giữ trọng số giữa các round. Runner W06 tái dùng 1 server + `start_next_round()` và gọi các hàm helper đã test của bridge.
2. `scripts/w05_b3/run_local_round.py` đặt client_id là `label-0X` cho mọi kịch bản; với IID/time sẽ lệch tên so với `expected_num_samples.json` (`iid-0X`, `time-0X`). Runner W06 đặt tên theo kịch bản.
3. W0 là checkpoint A2 **đã train tập trung** nên FL bắt đầu từ mô hình tốt; so sánh IID/Non-IID sẽ nhìn thấy "quên/lệch" hơn là học từ đầu. Có `--init random` (thử nghiệm); cần nhóm quyết định dùng cái nào cho báo cáo.
4. Config A3 ghi `fixed_protocol_scaling`, nhưng checkpoint A2 dùng `train_only_standard_scaler` (bridge dùng scaler trong checkpoint). Cần A2/A3 xác nhận.
5. `FLServer` nạp checkpoint bằng `models.w04_a2.verify_checkpoint`, còn bridge dùng `models.w05_a2`. Test W05 chạy được; nếu gặp lỗi nạp checkpoint khi dựng server, đây là chỗ cần xem đầu tiên.
6. Trọng số lớp nghịch đảo tần suất rất lớn ở client thưa (node 4 nsiid, fuzzy 153 mẫu, ~3028 lần) có thể làm loss dao động; chưa có quyết định clip.
7. `source_line` của B1 đếm từ 0, của C1 đếm từ 1 (C1 = B1 + 1). Parser đặc trưng cần byte đã đổi từ hex sang số; truyền chuỗi hex sẽ ra sai mà không báo lỗi.
8. Metric chính thức theo config A3 gồm weighted_f1, precision, ROC-AUC, AP; runner W06 chỉ ghi macro_f1, accuracy, macro_recall, attack_recall, FPR và F1 từng lớp. Cần evaluator A3 (`scripts/w05_a3`) cho đủ bộ.
9. `--max-train-batches` làm mọi client có `num_samples` bằng nhau (trọng số FedAvg 0,2) nên **chỉ dùng cho smoke**, không dùng cho so sánh IID/Non-IID.
10. Python phải ≥ 3.11 (xem mục 0); README W05-B2 ghi 3.10.11 nên máy dựng theo đó sẽ lỗi khi import `models.w04_a2`.
11. Dirichlet thuần làm client lệch cỡ 6× (FedAvg bị client lớn chi phối); α=0.1 gần suy biến — chỉ dùng stress.

## 7. Trung thực về trạng thái (blocker / mock)
- **Đã chạy và kiểm chứng ở môi trường B1** (Python 3.11.18, torch 2.6.0 CPU, 1 CPU): pipeline dữ liệu end-to-end (raw SHA256 ✓, `frames.csv` dựng lại 4 lần cùng hash ✓, 8/8 checksum partition ✓, export 5 kịch bản + val ✓ khớp manifest, export lặp lại trùng từng byte ✓); **runner FL nhiều round chạy thật**: 12 run (4 kịch bản × 3 seed) trên bản thu nhỏ, 5/5 client được chấp nhận mọi round, early stopping và chọn round tốt nhất hoạt động, log client/round + bảng + biểu đồ sinh ra (`PRELIM_RESULTS_SCALED.md`); 60 test + 6 test W06 đạt.
- **Chưa làm / chưa xác nhận:**
  - **FL đầy đủ dữ liệu:** chưa chạy (ước tính ~8 phút/round, ~7 giờ/50 round/run trên 1 CPU). Kết quả hiện có chỉ là bản thu nhỏ (nhãn SCALED), không phải số chính thức.
  - **Docker:** chưa build/chạy được vì môi trường B1 không có Docker daemon. Đã rà và sửa 2 lỗi (Python 3.10 → 3.11; `command` trong compose bị ghi đè khi truyền tham số) và thêm `.dockerignore`. **Xác nhận bằng `scripts/w06_docker_smoke.sh`** (in `DOCKER SMOKE OK` khi khớp số đối chiếu).
  - **Chưa chạy thử trong thực tế:** `--final-test` (test toàn cục), `--init random`, profile 22f.
  - **Chưa có:** so sánh với baseline tập trung CFG-0, metric weighted_f1/precision/AUC/AP (cần evaluator A3).
- **Reviewer:** B1 ↔ B2 và B3 ↔ C2 **chưa xác nhận** (việc của người, không thể tự điền).
- Số FL trong `results/w06_mock_demo/` là **MOCK** (sinh bằng `w06_make_mock_logs.py`).
