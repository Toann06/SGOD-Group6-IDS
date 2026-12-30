# Hợp đồng Tích hợp Tạo Hash ở FL Client & Gửi Metadata/API cho Server (`SGOD-P3-W09-B3`)

- **Task ID:** `SGOD-P3-W09-B3` | **REQ:** `REQ-07`, `REQ-08`
- **Tham chiếu liên nhóm:**
  - `B1` (`src/w08_b1/from_package.py`, `src/w08_b1/hash_metadata.py`): `metadata_from_update_package()` dựng metadata v2 (`weights_hash`, `metadata_hash`, `nonce`, `round_id`, `num_samples`).
  - `B2` (`src/federated/serialization.py`): C3 binary serialization (`serialize_weights` / `deserialize_weights`).
  - `A2/C2` (`src/integration/fl_e2e_bridge.py`, `src/fl/server.py`, `src/fl/transport.py`): `ClientUpdatePackage` (`G4`), `encode_client_update`, `decode_client_update`, `FLServer.submit_update()`.

## 1. Luồng Client → Server API
1. **FL Client:**
   - Huấn luyện cục bộ (`run_local_mlp_fit`) và đóng gói `ClientUpdatePackage` (`G4`) kèm `weights_sha256`.
   - Gọi `prepare_client_hash_submission(pkg, ...)` để tạo:
     - `envelope`: Gói G4 đã mã hóa C3 (`weights` bytes).
     - `metadata`: Bản ghi `hash_contract v2` đầy đủ `weights_hash` và `metadata_hash`.
     - `payload_sha256`: SHA-256 của chuỗi byte C3 `envelope["weights"]`.
2. **Server API (`POST /fl/submit_update` hoặc `ClientHashAPIServer.handle_submission()`):**
   - Kiểm tra metadata & chống replay/reuse nonce qua `check_submission(metadata, ledger, expected_round=...)`.
   - Giải mã C3 `envelope` -> khôi phục thứ tự key PyTorch (`reorder_state_dict_for_model`) -> tính lại `weights_sha256`.
   - Đối chiếu `recomputed_weights_sha256 == metadata["weights_hash"]` và `FLServer.submit_update()`.
   - Trả về JSON: `{"accepted": bool, "status": str, "round_id": int, "client_id": str, "weights_hash": str, "metadata_hash": str}`.
