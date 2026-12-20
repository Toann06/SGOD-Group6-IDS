# SGOD-P3-W08-B2 — Canonical Serialization, Cross-Implementation Audit & Hash-vs-Poisoning (REQ-08)

- **Branch:** `feature/P3-W8-B2-canonical-serialization`
- **Base `main`:** `d7d2acf`
- **Owner:** B2 — Huỳnh Nhật Huy
- **Reviewer:** B1 / Group C

## 1. Kết luận kiến trúc C3 vs A2/C2
- `C3` (`src/federated/serialization.py`, `MAGIC_HEADER = b"SGOD"`, `FORMAT_VERSION = 1`) và `A2/C2` (`models/w05_a2/mlp_model.py::compute_state_dict_sha256`, domain tag `sgod-torch-bin-v1`) **không xung đột** mà phục vụ **2 tầng riêng biệt**:
  1. **C3 payload integrity:** sắp xếp key theo alphabet, băm SHA-256 trên `[Metadata Length][Metadata JSON][Little-Endian Tensor Bytes]`.
  2. **A2/C2 semantic `state_dict` identity:** giữ nguyên thứ tự đăng ký của PyTorch `Module`, băm `sgod-torch-bin-v1`.
- Ranh giới `C3 -> C2` bắt buộc gọi `reorder_state_dict_for_model(c3_deserialized, list(reg_state.keys()))` (như đã xác thực trong `src/integration/fl_e2e_bridge.py`).

## 2. Kết quả kiểm thử đã xác thực
- `tests/federated/test_w08_canonical_serialization.py`: **3 passed** (bao gồm 2 frozen checkpoints thực, trường hợp hợp lệ, sai magic/corrupted bytes, sai tensor dtype/shape, và chứng minh `poison_c3_roundtrip_valid=True` nhưng `poison_detected_by_hash_alone=False`).
- Combined B2 regression (`tests/federated tests/preprocessing tests/unit/data_validation -q`): **263 passed**.
- `results/federated/week08/checkpoint_serialization_audit.json`: cả 2 checkpoints `b2_baseline_a_23` (49,003 bytes) và `b2_baseline_b_22` (48,491 bytes) đều `PASS`.
- `results/federated/week08/hash_vs_poisoning_demo.json`: khẳng định SHA-256 chỉ bảo vệ toàn vẹn truyền tải, **không** phát hiện model poisoning.

## 3. Tài liệu đề xuất cho cuộc họp B+C ngày 23/12
- Xem bản nháp: `docs/federated/DRAFT_CANONICAL_HASH_SPEC.md` (giữ trạng thái `DRAFT` cho tới khi B+C thống nhất ngày 23/12 và Group C kiểm chứng đọc/ghi ngày 26/12).
