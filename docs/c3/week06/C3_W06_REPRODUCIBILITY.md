# SGOD-P2-W06-C3 — Hướng dẫn tái lập & bàn giao reviewer

**Task:** `SGOD-P2-W06-C3`
**Owner:** C3 · **Reviewer đề xuất:** A4 · **REQ:** REQ-05
**Ngày cập nhật:** 24/12/2026

Tài liệu này mô tả các bước reviewer có thể tự chạy lại để kiểm chứng phần định dạng weights, version mismatch, dữ liệu partition và log FL của C3.

## 1. Yêu cầu môi trường

- Windows PowerShell.
- Python 3.11 trở lên.
- Repository ở trạng thái `main` đã gồm B1/B3/A2/C2/C3.
- PyTorch, pytest và NumPy.

Chạy từ thư mục gốc repository:

```powershell
Set-Location .
$ROOT = (Get-Location).Path
```

Kiểm tra Python:

```powershell
python --version
python -c "import torch, numpy, pytest; print('torch=', torch.__version__); print('numpy=', numpy.__version__); print('pytest=', pytest.__version__)"
```

## 2. Kiểm thử C3: serialization và version mismatch

Chạy nhóm test liên quan:

```powershell
python -m pytest `
  tests\unit\federated\test_serialization.py `
  tests\unit\federated\test_fl_transport.py `
  tests\unit\federated\test_serialization_endian.py `
  tests\unit\federated\test_fl_tcp_loopback.py `
  tests\unit\federated\test_model_change_compatibility.py `
  tests\test_fl_server.py `
  tests\integration\test_fl_e2e_w05.py `
  tests\integration\test_w06_cnn_runner.py `
  -q
```

Lưu log có thể bàn giao:

```powershell
New-Item -ItemType Directory -Force -Path results\c3\week06 | Out-Null

python -m pytest `
  tests\unit\federated\test_serialization.py `
  tests\unit\federated\test_fl_transport.py `
  tests\unit\federated\test_serialization_endian.py `
  tests\unit\federated\test_fl_tcp_loopback.py `
  tests\unit\federated\test_model_change_compatibility.py `
  tests\test_fl_server.py `
  tests\integration\test_fl_e2e_w05.py `
  tests\integration\test_w06_cnn_runner.py `
  -q 2>&1 |
  ForEach-Object { $_ -replace '(?i)[A-Z]:\\Users\\[^\\]+\\AppData\\Local\\Programs\\Python\\Python[0-9.]+', '<PYTHON_ENV>' } |
  Tee-Object -FilePath results\c3\week06\c3_w06_weight_compatibility_tests.txt
```

Artifact mong đợi:

- `65 passed` cho bộ test C3/FL liên quan sau khi thêm CNN integration.
- Log test không chứa đường dẫn người dùng máy cá nhân.
- Nếu mở log bằng UTF-16 cũ, chuyển sang UTF-8 trước khi commit.

Các test checkpoint cần có ba checkpoint thật:

- `checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt`
- `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt`
- `checkpoints/w06_a2/lstm_b2_baseline_a_23_best.pt`

Test chỉ xác nhận serializer/metadata có thể round-trip. Nó không tự chứng minh hai kiến trúc sequence đã tham gia FedAvg.

## 3. Kiểm thử B3 và A3

Chạy unit test B3:

```powershell
python -m unittest discover -s tests/w06 -v
```

Chạy đối chứng mô hình A3:

```powershell
python -m pytest tests/w06_a3/test_w06_a3_comparison.py -v
```

Artifact liên quan:

- `outputs/w06_b3/test_results.txt`
- `outputs/w06_b3/scaled_smoke/fl_comparison_scaled.csv`
- `outputs/w06_b3/scaled_smoke/fl_runs_scaled.csv`
- `results/w06_a3/`
- `reports/a3/week06/A3_W06_Model_Comparison_Report.md`

Kết quả A3 mô tả đối chứng mô hình cục bộ; không được ghi là kết quả FL hoặc kết quả thí nghiệm đầy đủ.

## 4. Chuẩn bị dữ liệu export thật

Đã có raw HCRL trong `data/raw/HCRL/`, partition trong `data/partitions/v1/` và `frames.csv` trong `data/processed/c1/`.

Thiết lập các thư mục:

```powershell
$CLEAN = Join-Path $ROOT "data\processed\c1"
$EXPORT = Join-Path $ROOT "data\w06_export"
```

Tạo export IID:

```powershell
python -m src.partition.export_client_data $CLEAN $EXPORT iid_K5_seed42
```

Tạo export Non-IID α=0.5:

```powershell
python -m src.partition.export_client_data $CLEAN $EXPORT label_K5_a0.5_nsiid_seed42
```

Hoặc Dirichlet thuần α=0.5 nếu A3/nhóm chọn kịch bản này:

```powershell
python -m src.partition.export_client_data $CLEAN $EXPORT label_K5_a0.5_seed42
```

Tạo tập global validation/test:

```powershell
python -m src.partition.export_global_eval $CLEAN $EXPORT
```

Kiểm chứng export:

```powershell
python scripts/w06_verify_export.py $EXPORT iid_K5_seed42 `
  --manifest results/w06_b1/manifests/all_manifests.json

python scripts/w06_verify_export.py $EXPORT label_K5_a0.5_nsiid_seed42 `
  --manifest results/w06_b1/manifests/all_manifests.json
```

Mỗi lệnh phải kết thúc bằng `ALL OK`.

## 5. Smoke MLP 3 round

Smoke hiện được chạy trên export đầy đủ với giới hạn ở nhóm flag tùy chọn, hoặc trên dữ liệu thu nhỏ đã tạo riêng. Không dùng kết quả smoke làm kết quả chính thức.

```powershell
python scripts/w06_run_fl_rounds.py `
  --scenario iid_K5_seed42 `
  --export-root $EXPORT `
  --rounds 3 `
  --out-dir outputs/w06/check_iid
```

```powershell
python scripts/w06_run_fl_rounds.py `
  --scenario label_K5_a0.5_nsiid_seed42 `
  --export-root $EXPORT `
  --rounds 3 `
  --out-dir outputs/w06/check_noniid
```

Không thêm `--scaled-subsample` với export đầy đủ vừa tạo. Chỉ thêm flag này khi export thực sự là bản thu nhỏ 2% train/10% validation.

Các artifact mong đợi trong `--out-dir`:

- `run_config.json`
- `round_metrics.csv`
- `client_round_metrics.csv`
- `confusion/`
- `best_round.json`
- `best_global_state.pt`
- `round_history_c2.json`

## 6. Thí nghiệm FL đầy đủ với CNN W06

Nhóm đã chọn 1D-CNN 23f làm model W06. Runner tự lấy checkpoint từ config:

- `cnn1d_seq`, version `2.0.0`, `sequence_3d`, sequence length 16;
- `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt`.

Ví dụ chạy CNN 23f cho một scenario/seed (dùng export đầy đủ, không bật `--scaled-subsample`, `--max-train-batches` hoặc `--eval-max-rows`):

```powershell
python scripts/w06_run_fl_rounds.py `
  --config configs/w06/experiment_config_w06.json `
  --scenario label_K5_a0.5_nsiid_seed42 `
  --export-root $EXPORT `
  --checkpoint "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt" `
  --rounds 50 `
  --early-stopping-patience 5 `
  --local-epochs 1 `
  --seed 42 `
  --final-test `
  --out-dir outputs/w06/cnn1d_23f_noniid_s42
```

`--final-test` evaluates the best global checkpoint selected on validation. To repeat with training seeds 43 and 44, change `--seed` and `--out-dir` so each run has a separate output directory. The non-IID choice is still pending A3/group confirmation; do not describe the selected scenario as final until confirmed.

The runner constructs `sequence_3d` inputs with the W06-A2 causal feature/scaler contract and B1 `source_line` boundaries, then transports sequence model G3/G4 weights through C3. CNN integration has a synthetic one-round test; the real HCRL full runs and Docker smoke are still pending.

## 7. Docker

Kiểm tra Docker:

```powershell
docker version
docker compose -f infrastructure/compose.w06.yaml config
docker build -f infrastructure/Dockerfile.w06 -t sgod-w06-fl:1.0.0 .
```

Nếu Docker daemon hoạt động, chạy smoke:

```powershell
$EXPORT_ROOT = $EXPORT

$env:EXPORT_ROOT = $EXPORT_ROOT
bash scripts/w06_docker_smoke.sh
```

The checked-in Docker reference smoke explicitly uses the legacy MLP checkpoint and validates its recorded reference metrics; it does not count as CNN Docker evidence. For CNN Docker validation, pass the CNN checkpoint and a verified W06 export to the runner, then retain the run log and `run_config.json`.

Nếu Bash không có trong môi trường Windows, ghi rõ trong báo cáo là Docker chưa được nghiệm thu trong môi trường đó. Không ghi `DOCKER SMOKE OK` khi chỉ kiểm tra Dockerfile hoặc `docker compose config`.

## 8. Checklist reviewer C3

Reviewer xem xét các mục sau:

- [ ] C3 test/log pass.
- [ ] Không còn đường dẫn máy cá nhân trong log/document.
- [ ] Mismatch `model_id`, `model_version`, `model_signature`, key, shape, dtype và hash đều có mã lỗi/log tương ứng.
- [ ] Export IID/Non-IID khớp manifest.
- [ ] Smoke ghi rõ `smoke=true` hoặc dữ liệu thu nhỏ.
- [ ] FL đầy đủ chạy bằng export thật và config đã khóa.
- [ ] Round/client log có số update accepted/rejected.
- [ ] CNN/LSTM chỉ được ghi là PASS nếu đã chạy qua sequence adapter + C2 FedAvg; không dùng kết quả local A3 thay bằng bằng chứng FL.
- [ ] Docker smoke có log thực tế.
- [ ] Blocker, mock, phạm vi chưa hoàn tất và ngày review được ghi rõ.

## 9. Giới hạn nghiệm thu

C3 chỉ đánh dấu phần serialization/version mismatch PASS khi test và log đã tái lập. Không tuyên bố:

- CNN/LSTM tương thích FL nếu chỉ test round-trip state_dict.
- Bản smoke hoặc dữ liệu thu nhỏ là kết quả chính thức.
- Đổi model architecture không cần cập nhật signature/config/bridge.
- Hash hoặc blockchain chứng minh weights là lành tính.
