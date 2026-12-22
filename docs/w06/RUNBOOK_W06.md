# RUNBOOK W06 — dựng dữ liệu, kiểm chứng, chạy FL, Docker

Yêu cầu: **Python 3.11+** (3.10 lỗi `datetime.UTC`), `numpy pandas scikit-learn matplotlib pytest` (+ `torch` CPU cho bước C). Gốc repo = bản `main` mới nhất đã gồm bridge W05/C2/C3/A2, **đè gói này lên gốc repo** (đường dẫn trong gói là đường dẫn tương đối của repo). Dung lượng trống: ~7 GB cho 1 kịch bản (cache 1,4 GB + frames.csv 1,75 GB + export 1,4 GB + val/test 0,55 GB).
Đặt `export RAW=<thư mục raw HCRL>` (kiểm `sha256sum -c SHA256SUMS.txt` phải 6/6 OK) và `export PYTHONPATH=.`

## A. Dựng dữ liệu (≈ 10 phút / 1 CPU; mỗi lệnh < 5 phút)
```bash
python -m src.partition.build_index --raw-dir $RAW --repo-root . --out data/partitions/_cache/index.npz
python -m src.partition.partition_data --config configs/partition_config.json --output data/partitions/v1 \
       --summary-dir results/partition/v1_rerun --log-file logs/partition_run.log     # so checksums.sha256 với results/partition/v1 → 8/8 trùng
python -m src.partition.client_train_stats extract --raw-dir $RAW                      # cache đặc trưng (~3,5 phút)
python scripts/w06_build_frames.py $RAW $CLEAN --reset
python scripts/w06_build_frames.py $RAW $CLEAN DoS_dataset.csv Fuzzy_dataset.csv gear_dataset.csv   # theo đúng thứ tự nguồn
python scripts/w06_build_frames.py $RAW $CLEAN RPM_dataset.csv normal_run_data.txt
sha256sum $CLEAN/frames.csv        # phải bằng results/w06_b1/manifests/c1_frames_csv.sha256
```
(`$CLEAN` là thư mục NGOÀI `$RAW`. Nếu máy mạnh, thay 3 lệnh frames bằng `python -m src.c1_cleaner --input-dir $RAW --output-dir $CLEAN_NEW` — kết quả giống hệt.)
```bash
for S in iid_K5_seed42 label_K5_a0.5_nsiid_seed42 label_K5_a0.5_seed42; do
  python -m src.partition.export_client_data $CLEAN $EXPORT $S
  python scripts/w06_verify_export.py $EXPORT $S --manifest results/w06_b1/manifests/all_manifests.json   # phải in ALL OK
done
python -m src.partition.export_global_eval $CLEAN $EXPORT     # val 1,912,480 / test 2,027,224
python scripts/w06_check_loader_contract.py $EXPORT/global/val $EXPORT/global/test $EXPORT/*/client_*/train
```
(`all_manifests.json` = gộp các manifest từng kịch bản; hoặc dùng `--manifest results/w06_b1/manifests/<scenario>.json` — script nhận cả hai dạng.)

## B. Kiểm tra class distribution (B2) — không cần raw
```bash
python scripts/w06_class_distribution_check.py        # → results/w06_b2/ ; phải in ALL PASSED
```

## C0. Chạy thu nhỏ (15 phút, không cần raw; dùng `W06_scaled_subsample_data.zip`)
```bash
python scripts/w06_run_fl_rounds.py --scenario iid_K5_seed42 --export-root $SCALED --scaled-subsample --rounds 3 --out-dir outputs/w06/check   # r0..r3 ≈ 0.9538/0.9682/0.9710/0.9738
for S in iid_K5_seed42 label_K5_a0.5_nsiid_seed42 label_K5_a0.5_seed42 label_K5_a0.1_nsiid_seed42; do for SEED in 42 43 44; do
  python scripts/w06_run_fl_rounds.py --scenario $S --export-root $SCALED --scaled-subsample --seed $SEED --out-dir outputs/w06/${S}_s${SEED}; done; done   # 12 run, ~1-2 phút/run
python scripts/w06_summarize_fl.py outputs/w06/*_s4* --out results/w06_prelim_scaled
```
Bản thu nhỏ tự tạo từ export: `python scripts/w06_make_subsample.py $EXPORT <scenario> $SCALED --f 0.02 --block 200 --seed 42`.

## C. Chạy FL
```bash
# smoke (bắt buộc chạy trước, ~vài phút)
python scripts/w06_run_fl_rounds.py --scenario iid_K5_seed42 --export-root $EXPORT --out-dir outputs/w06/smoke_iid \
       --rounds 2 --max-train-batches 5 --eval-max-rows 50000
# chính thức (config: 50 round, patience 5) cho từng kịch bản và seed 42/43/44
for SEED in 42 43 44; do for S in iid_K5_seed42 label_K5_a0.5_nsiid_seed42; do
  python scripts/w06_run_fl_rounds.py --scenario $S --export-root $EXPORT --seed $SEED --final-test \
         --out-dir outputs/w06/${S}_s${SEED}
done; done
python scripts/w06_summarize_fl.py outputs/w06/iid_K5_seed42_s42 outputs/w06/label_K5_a0.5_nsiid_seed42_s42 --out results/w06_summary
```
Tùy chọn: `--eval-clients` (client drift), `--init random`, `--checkpoint …b_22_best.pt` (profile 22f), `--config` khác.
Đầu ra mỗi run: `run_config.json`, `round_metrics.csv`, `client_round_metrics.csv`, `confusion/round_XXX.json`, `best_round.json`, `best_global_state.pt`, `final_test.json`, `round_history_c2.json`.

## D. Docker (chưa build được ở môi trường B1 — hãy xác nhận)
```bash
docker build -f infrastructure/Dockerfile.w06 -t sgod-w06-fl:1.0.0 .
EXPORT_ROOT=/abs/path/EXPORT docker compose -f infrastructure/compose.w06.yaml run --rm w06-fl \
    --scenario iid_K5_seed42 --out-dir /out/smoke_iid --rounds 2 --max-train-batches 5 --eval-max-rows 50000
```
**Xác nhận nhanh:** `EXPORT_ROOT=$SCALED bash scripts/w06_docker_smoke.sh` → phải in `DOCKER SMOKE OK`.
Dữ liệu mount read-only vào `/data`, kết quả ra `outputs/w06/`. `compose.yaml` cũ ở gốc repo chỉ là skeleton (lệnh in ra chữ), không dùng cho W06.

## E. Lỗi thường gặp
| Triệu chứng | Nguyên nhân/cách xử lý |
|---|---|
| `Dữ liệu client lệch partition B1` | export sai kịch bản hoặc partition khác version; chạy lại `w06_verify_export.py` |
| `metadata rows != partition rows` | `frames.csv` không khớp cache; dựng lại frames theo đúng thứ tự nguồn |
| `Output already exists` (c1_cleaner) | chọn thư mục output mới |
| Hết RAM khi chuẩn bị 23f | giảm client cache: chạy từng kịch bản, đóng ứng dụng khác; cần ~2–3 GB cho train + 0,2 GB cho val |
| Lỗi nạp checkpoint khi tạo FLServer | xem README_START_HERE mục 6.5 (w04_a2 vs w05_a2) |
