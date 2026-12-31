# SGOD-P3-W09-B1 — Test payload và metadata đúng version

REQ-08 | Owner: B1 | Reviewer đề xuất: B2 | Version: `w09-b1.2`

Kiểm tra hash SHA-256 canonical, metadata model/client/round/version, contract `v2`, serialization `sgod-torch-bin-v1` và metadata binding với gói G4. Bộ kiểm thử gồm 54 ca cho MLP 1.0.0 và 1D-CNN 2.0.0, sử dụng checkpoint GĐ2 có sẵn; không huấn luyện mới.

## 1. Chạy kiểm thử B1

Từ thư mục gốc repo (cần checkpoint MLP/CNN và các module W08/FL đã có trong dự án):

```bash
python -m pip install pytest numpy torch requests
python scripts/w09_b1_payloads.py make results/w09_b1/payloads
python scripts/w09_b1_payloads.py verify results/w09_b1/payloads
python -m pytest tests/w09_b1 -q -rs
```

Lệnh `make` yêu cầu thư mục đích chưa tồn tại; khi chạy lại hãy dùng đường dẫn mới. Test tương thích ledger C3 có thể bị skip nếu chưa có module `blockchain.simulator`.

## 2. API B → C

```python
from src.w09_b1.verify import verify_payload, verify_package_binding

status = verify_payload(metadata, payload_bytes, record,
                        expected_round=1, expected_model_id=model_id,
                        expected_model_version=model_version)
```

`metadata` theo hash contract v2; `payload_bytes` là trọng số canonical serialization; `record` là bản ghi ledger hoặc `None`. `verify_package_binding` kiểm tra metadata với G4 và ngữ cảnh round/model trước khi ghi ledger. Không thay thế FL validator. Hash canonical của state_dict khác SHA-256 của byte payload.

## 3. Kiểm thử tích hợp (sau khi có các dependency của nhóm)

Cần B3, C2, C3 và W08-C4. API `src/w09_b3/client_hash_api.py` kiểm tra G4 bằng FL validator trước khi ghi C3 ledger; gói sai model signature phải trả HTTP 422/INVALID và không tăng số bản ghi ledger, accepted update hoặc B1 preflight. FLServer chỉ nhận update hợp lệ sau bước ghi/readback.

```bash
python scripts/w09_b1_integration.py --out-dir results/w09_b1/integration
python scripts/w09_c3/run_w09_c3_payload_audit.py --out-dir results/w09_b1/c3_audit
python -m pytest tests/w09_b1 tests/w09_b3 tests/integration/test_w09_c2_server_hash_verification.py -q -rs
```

Kết quả kỳ vọng: 54/54 payload, 36/36 integration (gồm W08-C4 mock); pytest không có ca fail. Kết quả thực tế được in ở terminal, lưu local nếu cần. Không commit log hoặc dữ liệu sinh ra.

## 4. Lưu ý

- Các file payload, log, JSON report do script sinh nằm trong `results/w09_b1/`; chỉ giữ local, không commit. Có thể thêm `/results/w09_b1/` vào `.git/info/exclude` hoặc `.gitignore` theo quy ước nhóm.
- C3 và W08-C4 là simulator/mock, không phải blockchain/testnet thật.
- Hash khớp chỉ kiểm tra tính toàn vẹn, không chứng minh weights lành tính; model poisoning là test riêng.
