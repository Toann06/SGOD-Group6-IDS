# SGOD-P2-W05-C3: serialization weights qua nhiều round

## Căn cứ và phạm vi

Audit bám theo `docs/model_interface.md` và `docs/fl_contract.md`. Serializer C3 sắp xếp tensor theo tên; trước khi submit cho C2 cần khôi phục thứ tự khóa của model. Hash `weights_sha256` của state_dict được log riêng với checksum và SHA-256 của payload vận chuyển.

B1/B2 artifacts thật đã được materialize và kiểm định theo tài liệu bàn giao. Trong checkout này, B1 raw HCRL có sẵn; sau đó đã tái tạo index, membership, và B1 train folders. FL round dùng checkpoint W05-A2 thật cùng 5 client của `label_K5_a0.5_nsiid_seed42`.

## Artifact và cách chạy

- Multi-round runner trên partition thật: `scripts/w05_c3/run_real_multiround_audit.py`
- Config version 1.0.0: `configs/w05_c3_real_multiround.json`
- Ba-round serialization audit dùng mock deterministic để đối chiếu độc lập: `scripts/w05_c3/run_roundtrip_audit.py`
- Tests: `tests/w05_c3/`
- Hai-round real result: `results/weights_serialization/w05_c3_real_multiround.json`
- Ba-round mock checksum result: `results/weights_serialization/w05_c3_round_audit.json`
- Một-round integration evidence: `outputs/w05_b3/real_run/local_round_report.json`

Chạy full multi-round từ repo root:

```powershell
python scripts/w05_c3/run_real_multiround_audit.py --config configs/w05_c3_real_multiround.json
```

Chạy kiểm tra liên quan:

```powershell
python -m pytest tests/w05_c3 tests/unit/federated/test_serialization.py tests/unit/federated/test_fl_transport.py tests/test_fl_server.py tests/integration/test_fl_e2e_w05.py -q -p no:cacheprovider
```

## Kết quả real-data multi-round

Config chạy 2 round, 1 local epoch/round, batch size 512 trên toàn bộ partition của 5 client; không giới hạn batch.

- Cả 2 round `completed`; 5/5 client được chấp nhận mỗi round, không có update bị từ chối.
- Mỗi round FedAvg dùng chính xác `9,777,415` mẫu (`n_k` thực tế).
- Hash state đầu vào: round 1 `033a4e57...`; round 2 `90330e3d...`. Hash sau round 2: `cfed7cc0...`.
- G3 payload mỗi round được serialize lặp lại và checksum được tính lại độc lập; cả ba checksum khớp.
- 10 G4 client updates qua 2 round đều được decode, khôi phục thứ tự model, xác thực bởi C2 và có checksum serializer khớp phép tính độc lập.
- G4 payload có kích thước 49.003 bytes; từng update ghi `weights_sha256` riêng.

Kết quả `58 passed` cho bộ test tại lệnh trên. Còn một cảnh báo dependency pytest về alias `CallSpec2` sắp bị bỏ; test vẫn pass.

## Audit checksum bổ sung

`w05_c3_round_audit.json` có thêm kiểm tra 3 round deterministic mock: round-trip từng tensor chính xác, serialize lặp lại cho cùng state tạo payload giống hệt, checksum embedded khớp checksum tính độc lập. Audit này dùng để cô lập tính xác định của serializer; bằng chứng nhiều round huấn luyện thật nằm trong `w05_c3_real_multiround.json`.

## Giới hạn và bàn giao

- Đây là FL transport trong cùng tiến trình; chưa kiểm tra Flower, truyền qua mạng hoặc nhiều máy.
- DataLoader input là layout B1-exported mà B3 bridge hiện hỗ trợ; chưa kiểm tra trực tiếp B2 `LocalClientDataset` qua bridge.
- Reviewer đề xuất A4; chưa có phản hồi/duyệt reviewer được ghi nhận.
- SHA-256 kiểm tra toàn vẹn payload, không xác thực danh tính người gửi và không thay thế chữ ký số.
