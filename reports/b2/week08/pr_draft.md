# PR Draft — SGOD-P3-W08-B2 (REQ-08)

**Title:** `feat(B2): W08 canonical serialization audit, edge-case tests, and DRAFT hash spec (SGOD-P3-W08-B2)`
**Target branch:** `main` <- `feature/P3-W8-B2-canonical-serialization`
**Task / Owner:** `SGOD-P3-W08-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `27/12/2026`
**PR State:** **Draft** (giữ `DRAFT_CANONICAL_HASH_SPEC.md` ở trạng thái `DRAFT` cho tới khi B+C thống nhất `23/12`).

## Summary
- Kiểm toán tương thích C3 (`serialization.py`) vs A2/C2 (`compute_state_dict_sha256` `sgod-torch-bin-v1`) trên 2 frozen checkpoints thực.
- Phủ 12 nhóm test edge-case (`test_w08_canonical_serialization.py`) và chứng minh **Hash Integrity != Model Poisoning Detection**.
- Cập nhật `docs/federated/DRAFT_CANONICAL_HASH_SPEC.md` (giữ `DRAFT`): định nghĩa byte chính xác của `weights_sha256`, `serializer_checksum_sha256`, `payload_sha256`, `reorder_state_dict_for_model`, liên kết L1/L2/L3 với `W08-A2`, điểm mở cho `23/12` và acceptance tests cho Group C (`26/12`).

## Verification
- `tests/federated/test_w08_canonical_serialization.py`: **4 passed** (trên cả Python `3.10.11` và `3.11.9`).
- `tests/federated tests/preprocessing tests/unit/data_validation -q` (Python `3.10.11`): **264 passed**.
