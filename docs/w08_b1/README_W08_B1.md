# SGOD-P3-W08-B1: metadata model/client/round cho hash

REQ-08. Reviewer: B2. Theo `docs/blockchain/hash_contract.md` và `docs/fl_contract.md`.

## Code
| File | Nội dung |
|---|---|
| `src/w08_b1/hash_metadata.py` | Dựng, kiểm tra và băm metadata; `MockLedger` (mô phỏng, chỉ để test) |
| `src/w08_b1/from_package.py` | Metadata từ gói G4 (`ClientUpdatePackage`) |
| `src/w08_b1/run_metadata.py` | Metadata từ log FL đã chạy (`timestamp` là MOCK) |
| `scripts/w08_b1_*.py` | Ghi và kiểm lại khi chạy FL; dựng từ log; sinh vector đối chiếu |
| `results/w08_b1/golden_vectors.json` | Vector cố định để B và C đối chiếu |

## Cách chạy (từ gốc repo)
```
pip install pytest numpy torch
python -m pytest tests/w08_b1 -q -rs
```
Test cần dữ liệu hoặc module của task khác sẽ tự skip và ghi lý do.

Kiểm `weights_hash` của từng bản cập nhật trên dữ liệu thật (thêm `--scaled-subsample` nếu dùng bản thu nhỏ):
```
python scripts/w08_b1_capture_fl.py run <thư_mục_mới> --scenario iid_K5_seed42 --export-root <export> --rounds 3 --out-dir <thư_mục_log>
python scripts/w08_b1_capture_fl.py verify <thư_mục_mới>
```
Không commit hai thư mục đầu ra.

## Quy ước
- `weights_hash` là digest chuẩn của `state_dict` (`sgod-torch-bin-v1`), không phải SHA-256 của payload truyền đi.
- `timestamp` giữ nguyên `submitted_at_utc`, không đổi dạng.

## Giới hạn
- Hash khớp chỉ chứng minh dữ liệu không đổi so với bản đã ghi, **không** phát hiện model poisoning.
- Chưa nối vào `FLServer` (W08-C2) và chưa dùng blockchain thật; simulator W08-C3 là mô phỏng trong bộ nhớ.
- `capture_fl` đã chạy trên bản HCRL **thu nhỏ** (SCALED): `iid`, `label_a0.5_nsiid`, `label_a0.5`, 3 round, 45 bản cập nhật, không đạt: 0. Chưa chạy trên dữ liệu đầy đủ.
- `FLServer` chưa nạp được 1D-CNN v2.0.0.
- `update_id`, `nonce` do bridge sinh xác định: trùng giữa các lần chạy cùng `task_id`.
