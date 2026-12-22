# W08-B2 — Tài liệu chuẩn bị họp B+C ngày 23/12/2026 (DRAFT)

> **Trạng thái:** `DRAFT` — Phục vụ thống nhất định dạng hash B+C ngày `23/12/2026`. Không tự ý chốt `hash_contract.md` hay sửa implementation của B1/C3.

## 1. Bảng Compatibility Mapping

| Cặp đối chiếu | Phân loại | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| `W08-B1 weights_hash` vs `A2/C2/C3 weights_sha256` | `SEMANTICALLY_EQUIVALENT` | Cùng chuỗi 64-hex `sgod-torch-bin-v1`, chỉ khác tên trường (`hash_contract.md` vs `fl_contract.md`). |
| `W08-B1 golden_vectors.json` (`canonical_json` -> `metadata_hash`) | `EXACT_MATCH` | Đã tái tính khớp SHA-256 UTF-8 JSON chuẩn hóa (`sort_keys=True`, `separators=(",",":")`). |
| `weights_sha256` vs `C3 serializer_checksum_sha256` | `DIFFERENT_HASH_LAYER` | Tầng semantic `state_dict` vs tầng payload nhị phân C3 (`SGOD` v1). |
| `serializer_checksum_sha256` vs `payload_sha256` | `DIFFERENT_HASH_LAYER` | Tầng payload C3 vs toàn bộ envelope transport G3/G4. |
| `mlp_model::compute_state_dict_sha256` vs `w08_a2::compute_canonical_weights_sha256` | `CONTRACT_CONFLICT` | Thứ tự khóa registration order (`mlp_model`) vs `sorted(keys)` (`w08_a2`). |
| `hash_contract.md §4.4` (`"v1"`) vs `fl_contract.md` / `W08-B1` (`"sgod-torch-bin-v1"`) | `CONTRACT_CONFLICT` | Cần chốt `"sgod-torch-bin-v1"` làm giá trị chuẩn duy nhất. |
| Group C real Blockchain read/write | `NOT_VERIFIABLE` | Chưa có code/log từ Group C (mốc `26/12/2026`). |

## 2. Điểm đã thống nhất & Điểm cần B+C phê duyệt ngày 23/12
- **Đã thống nhất về kỹ thuật:** Tách bạch On-chain (`weights_hash` + metadata `v2`) và Off-chain (`state_dict` qua C3); bắt buộc `reorder_state_dict_for_model` tại ranh giới `C3 -> C2`; hash chỉ kiểm chứng integrity, **không** phát hiện model poisoning.
- **Cần B+C phê duyệt (23/12):**
  1. Chuẩn hóa tên trường `weights_hash` (on-chain) ánh xạ 1–1 từ `weights_sha256` (off-chain).
  2. Chốt `serialization_version = "sgod-torch-bin-v1"` (cập nhật ví dụ `"v1"` trong `hash_contract.md §4.4`).
  3. Chốt thứ tự khóa canonical cho `compute_state_dict_sha256` khi tái tính độc lập ngoài PyTorch `Module`.
  4. Chốt nguồn `timestamp` thật (`submitted_at_utc`) thay placeholder `MOCK` trong `W08-B1`.

## 3. Đề xuất Acceptance Tests cho Group C (26/12/2026)
1. **Golden Vector Write/Read:** Ghi `A_required_only` và `B_with_optional` lên ledger/contract và đọc lại khớp `metadata_hash` & `weights_hash`.
2. **Tamper Rejection:** Đổi 1 bit ở `weights_hash` hoặc `metadata_hash` -> verify trả `METADATA_MISMATCH` / `INVALID`.
3. **Replay & Nonce Reuse:** Gửi lại cùng `(task_id, round_id, participant_id)` hoặc tái sử dụng `nonce` -> trả `DUPLICATE_UPDATE` / `NONCE_REUSED`.
4. **Cross-Process Determinism:** Client Python và Blockchain Verifier chạy độc lập đều ra cùng `metadata_hash`.
