# SGOD-P3-W09-B1: test payload và metadata đúng version

REQ-08. Reviewer đề xuất: B2. Version bộ payload và API: `w09-b1.1`.

## Cách chạy (từ gốc repo)
```
pip install pytest numpy torch
python scripts/w09_b1_payloads.py make   <thư_mục_mới>
python scripts/w09_b1_payloads.py verify <thư_mục_mới>
python -m pytest tests/w09_b1 -q -rs
```
Trên Windows đặt `PYTHONUTF8=1` để in được tiếng Việt. Không commit thư mục sinh ra.

## API cho C (mốc B→C 29/12, chờ C xác nhận)
```python
from src.w09_b1.verify import verify_payload
status = verify_payload(metadata, payload_bytes, record,
                        expected_round=..., expected_model_id=..., expected_model_version=...)
```
- `metadata`: dict v2 (dựng bằng `src/w08_b1`). `payload_bytes`: `serialize_weights(state_dict)`.
- `record`: bản ghi C đọc từ sổ cái (cần `weights_hash`, `metadata_hash`), hoặc `None`.
- `status`: mã hash_contract §8.2. Trùng `update_id`, `nonce` được kiểm lúc ghi (`check_submission`).

## Bộ ca kiểm (mỗi ca có cho MLP 1.0.0 và 1D-CNN 2.0.0)
Đúng hash; trọng số bị sửa; payload cụt; metadata bị sửa; sai version (model, contract, serialization);
sai thuật toán; sai format; chưa ghi sổ cái; sai round; gửi lại; trùng `update_id`; dùng lại `nonce`.
Danh sách và mã mong đợi nằm trong `manifest.json`.

## Giới hạn
- Trọng số sau huấn luyện là MOCK; sổ cái là mô phỏng.
- Ca `poisoned-but-recorded` trả `VALID`: hash **không** chứng minh trọng số lành tính; poisoning cần test riêng.
- Chưa chạy end-to-end với C (mốc 31/12).
