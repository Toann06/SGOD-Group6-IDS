# Hợp đồng Payload mẫu & Client Hash Verification (`SGOD-P3-W08-B3`)

- **Task ID:** `SGOD-P3-W08-B3` | **REQ:** `REQ-07`, `REQ-08`, `REQ-09`
- **Tham chiếu liên nhóm:**
  - `B1` (`src/w08_b1/hash_metadata.py`): Metadata v2 (`weights_hash`, `metadata_hash`, `nonce`, `round_id`, `num_samples`).
  - `B2` (`src/federated/w08_serialization_audit.py`): Phân tách 2 tầng hash — `weights_sha256` (`sgod-torch-bin-v1` trên PyTorch registration order) và `C3 serializer_checksum_sha256` (trên `[MetaLen][MetaJSON][Little-Endian TensorBytes]`).
  - `A2/C2/C3` (`src/integration/fl_e2e_bridge.py`, `src/fl/transport.py`): Đóng gói `ClientUpdatePackage` (`G4`) và mã hóa nhị phân C3.

## 1. Các kịch bản Payload mẫu & Kỳ vọng kiểm chứng

| Kịch bản (`scenario`) | Mô tả tác động | C3 Decode | `weights_sha256` | Metadata Match | Trạng thái kỳ vọng |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `intact` | Payload C3 và `weights_sha256` nguyên vẹn | OK | Khớp | Khớp | `PASS` |
| `tampered_weights` | Sửa giá trị 1 tensor trọng số nhưng giữ nguyên `weights_sha256` cũ | OK | Lệch | Khớp | `FAIL` (`WEIGHTS_HASH_MISMATCH`) |
| `tampered_c3_bytes` | Lật 1 byte trong luồng nhị phân C3 sau khi encode | Lỗi checksum | - | - | `FAIL` (`C3_PAYLOAD_CORRUPTED`) |
| `tampered_metadata` | Sửa `num_samples` sau khi đã chốt `metadata_hash` | OK | Khớp | Lệch | `FAIL` (`METADATA_MISMATCH`) |
| `poisoned_consistent` | Đầu độc trọng số (`scale=-10.0`) rồi **tự băm lại** đúng `weights_sha256` & C3 | OK | Khớp | Khớp | `PASS_INTEGRITY_ONLY` (minh họa `REQ-09`: hash hợp lệ ≠ mô hình sạch) |
