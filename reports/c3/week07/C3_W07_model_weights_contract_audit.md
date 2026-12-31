# SGOD-P2-W07-C3 — Model Weights Contract Audit

- **Owner:** C3
- **Reviewer đề xuất:** A4
- **REQ:** REQ-05
- **Ngày kiểm tra:** 26/12/2026
- **Trạng thái:** FL weights contract tương thích có điều kiện; blockchain chưa được tích hợp/nghiệm thu.

## 1. Phạm vi và đầu vào đã đối chiếu

- `docs/model_interface.md` §§6–8: model signature, state_dict, serialization, checkpoint sidecar.
- `docs/fl_contract.md` §§3–7: G3/G4 packages, metadata và quy tắc validate.
- `docs/blockchain/hash_contract.md` Draft v0.2: `weights_hash`, metadata hash và `serialization_version`.
- `src/federated/serialization.py`, `src/fl/transport.py`, `src/fl/validation.py` và các test serializer/FL.
- W06 experiment config, checkpoint CNN1D 23-feature và W07-A2 release manifest.
- W07-A1 integration review; W07-A3 metric/provenance report; W07-B3 config, per-client/round export và stability/checkpoint manifests; W07-C2 loopback benchmark.

## 2. Kết luận contract

### Đã đối chiếu được

1. W06 config chọn `cnn1d_seq`, version `2.0.0`, `sequence_3d`, sequence length 16 và checkpoint CNN1D 23-feature làm ứng viên primary. Checkpoint sidecar cung cấp `model_signature`, keys/shapes, `state_dict_sha256`, `checkpoint_sha256` và serialization format.
2. G3/G4 mang `task_id`, `round_id`, model ID/version/signature; G4 còn có `client_id`, `update_id`, `num_samples`, `weights_sha256`, `nonce` và timestamp.
3. C3 binary transport `sgod-torch-bin-v1` sắp tensor theo tên, dùng little-endian tensor bytes và checksum metadata + tensor bytes. C2 validator yêu cầu state_dict tương thích model, float32, finite, CPU/contiguous và tính lại hash trước khi chấp nhận update.
4. Hash G4 đang được C2 xác minh là `compute_state_dict_sha256()` — không phải checksum nhúng trong serializer, cũng không phải SHA-256 của toàn bộ payload. Thuật toán chi tiết được ghi trong `docs/blockchain/hash_contract.md` §4.3.
5. W07-A2 manifest ghi `c3_c2_fl_check.status = PASS` cho CNN 23f, CNN 22f và MLP 23f; bao gồm wire bytes, payload hash, canonical state-dict hash và hai cờ hash match. Đây là bằng chứng kiểm tra model/transport, không phải bằng chứng FL multi-round hay blockchain.
6. W07-B3 cung cấp evidence từ **2 kịch bản × 5 rounds × 5 client = 50 G4 records**. Audit mới kiểm tra client/round identity không trùng, 50/50 accepted, không mock, `num_samples` dương và không vượt partition, `weights_sha256` dạng SHA-256 64-hex, kích thước payload 49,003 byte khớp benchmark C2 MLP, và summary/stability/checkpoint manifests nhất quán.
7. W07-A1/A3 xác nhận đúng phạm vi evidence: W07-B3 dùng **MLP scaled**, còn 9 runs full-scale CNN đang pending. Benchmark C2 cũng đo MLP trên TCP loopback, không thể dùng làm latency CNN hay mạng thật.

### Mismatch cần được nhóm chốt trước khi ghi on-chain

| Vấn đề | Hiện trạng | Việc cần chốt |
|---|---|---|
| Ý nghĩa `weights_hash` | Draft §3.3 có thể được hiểu là hash của serialized bytes; C2 thực tế yêu cầu canonical state-dict hash | A1/A4/mentor xác nhận ánh xạ `weights_sha256` → `weights_hash` theo `compute_state_dict_sha256()` để C2 và blockchain cùng đối chiếu một digest |
| `serialization_version` | Draft ví dụ `"v1"`; transport dùng định dạng `"sgod-torch-bin-v1"` và binary header version `1` | Dùng `"sgod-torch-bin-v1"` trong metadata; giữ header integer `1` như chi tiết format |
| Model binding | G3/G4 có `model_signature`; danh sách trường bắt buộc trong metadata hash v2 chưa có trường đó | Xác nhận đưa `model_signature` vào metadata được hash/ghi nhận để update gắn với schema model |
| Phiên bản contract | Tài liệu là Draft v0.2; metadata hash section gọi `contract_version: "v2"` | Xác nhận đây là hai version namespace khác nhau và ghi mapping rõ trong schema |
| Tính hash ngoài Python | Hash hiện ghép `Python_str(tuple(shape))` | Nếu verifier không dùng Python, chốt biểu diễn byte language-neutral hoặc dùng implementation tương thích |
| Quy tắc chain | Chưa có giao dịch/contract blockchain trong bằng chứng này | Chốt nền tảng/mô phỏng, khóa record, chống duplicate/replay và xử lý record không tồn tại trước tích hợp |

## 3. Bằng chứng kiểm thử

Lệnh chạy từ repo root:

```powershell
python -m pytest `
  tests\unit\federated\test_serialization.py `
  tests\unit\federated\test_fl_transport.py `
  tests\unit\federated\test_model_change_compatibility.py `
  tests\unit\federated\test_serialization_endian.py `
  tests\unit\federated\test_fl_tcp_loopback.py `
  tests\test_fl_server.py `
  tests\integration\test_fl_e2e_w05.py `
  tests\integration\test_w06_cnn_runner.py `
  tests\w07_a2\test_w07_a2_demo_release.py `
  -q -p no:cacheprovider
```

Lần chạy trên Windows, Python 3.12.8: **87 passed, 1 failed**. 87 kiểm tra serialization, G3/G4, round-trip checkpoint, validation server, loopback và FL integration đạt. Test còn lại phát hiện checksum stale trong `results/w07_a2/SHA256SUMS.txt`; phép đối chiếu độc lập tìm thấy 12 artifact W07-A2 không khớp checksum lưu sẵn:

- `docs/w07_a2/README.md`
- `reports/a2/week07/Bao_cao_SGOD_P2_W07_A2.md`
- `results/w07_a2/w07_a2_calibration_sweep.csv`
- `results/w07_a2/w07_a2_demo_release_manifest.json`
- `results/w07_a2/w07_a2_input_perturbation_stress.csv`
- `scripts/w07_a2/__init__.py`, `scripts/w07_a2/run_w07_a2_demo_freeze.py`
- `src/w07_a2/__init__.py`, `src/w07_a2/demo_release_adapter.py`
- `tests/w07_a2/__init__.py`, `tests/w07_a2/test_w07_a2_demo_release.py`

Đây là blocker integrity của gói A2 có sẵn, không phải lỗi serializer C3. Không tái tạo checksum trong task này để tránh che khuất thay đổi nguồn; cần A2 tạo lại manifest/checksums sau khi xác nhận nội dung.

Chạy lại cùng bộ test, loại trừ riêng test kiểm tra SHA256SUMS stale: **87 passed, 1 deselected**. Log đã lưu tại [c3_w07_weights_contract_tests.txt](../../../results/c3/week07/c3_w07_weights_contract_tests.txt). Có một cảnh báo dependency pytest `CallSpec2` deprecated; không làm test thất bại.

Các checkpoint/weights round-trip được kiểm tra bởi `tests/unit/federated/test_model_change_compatibility.py`. Manifest W07-A2 là kết quả đã lưu, không thay thế việc chạy lại full demo/FL.

### Kiểm chứng bổ sung từ artifact W07-A/B

- Chạy `python scripts/w07_c3/audit_w07_b3_weights.py`: **`PASS_LOG_CONTRACT_CHECKPOINT_BYTES_UNAVAILABLE`**, 50 G4 updates được đối chiếu; report JSON ở [w07_b3_weights_contract_audit.json](../../../results/c3/week07/w07_b3_weights_contract_audit.json).
- Chạy `python -m unittest discover -s tests/w07_b3 -v`: **2 passed**. Kiểm tra mới `python -m unittest tests.w07_c3.test_w07_b3_weights_audit -v` kiểm tra audit W07 thực tế và phát hiện duplicate client-round: **2 passed**.
- Bộ serialization/FL trên main: **67 passed**. A2 artifact checksum issue ở trên vẫn tồn tại.
- Audit kiểm tra log/metadata invariants, **không tính lại từng `weights_sha256` từ tensor bytes** vì B3 CSV không lưu raw update payload; checkpoint `.pt` của hai run cũng không có trong checkout để tái hash. Manifest lưu SHA không thay thế được bytes.
- Log gộp các lệnh và kết quả lần xác minh mới nhất: [w07_c3_validation.txt](../../../results/c3/week07/w07_c3_validation.txt).

## 4. Blockers và dữ liệu cần lấy

Đã có checkpoint gốc và config để review hợp đồng, nhưng chưa có bytes checkpoint được FL tạo ra và raw per-update payload của hai run B3 để tính lại hash. Cần lấy/nhận các **artifact và quyết định/phê duyệt** sau:

1. A4 review/accept kết luận hash và ranh giới hash.
2. A1/A4/mentor phê duyệt digest canonical state_dict làm on-chain `weights_hash`, và có/không đưa `model_signature` vào metadata hash.
3. Mentor/nhóm chốt mapping version contract, serialization version và blockchain thực hay mô phỏng.
4. B3/C4 cung cấp checkpoint bytes và raw per-update artifact/log có payload để C3 tính lại digest; xác nhận/tái tạo manifests nếu artifact đã đổi.
5. A2 xác nhận rồi tái tạo SHA256SUMS của release W07-A2; chạy lại test integrity để đóng blocker.
6. Xác nhận deadline nghiệm thu: phần task được giao ghi feature freeze 25/12 và demo 26–27/12; hai tài liệu kế hoạch/requirements mô tả W07 freeze 31/12, demo 02–03/01.

## 5. Giới hạn

- Hash match chứng minh nội dung khớp digest tham chiếu; không chứng minh update là lành tính và không ngăn model poisoning.
- Kiểm thử endian hiện là byte-level/simulation trên host little-endian; chưa có host big-endian thực.
- Chưa ghi/đọc hash on-chain, chưa chạy FL + blockchain end-to-end, chưa có reviewer sign-off.
