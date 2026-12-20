# PR Draft — SGOD-P3-W08-B2 (REQ-08)

**Title:** `feat(B2): W08 canonical serialization audit, edge-case tests, and DRAFT hash spec (SGOD-P3-W08-B2)`
**Target branch:** `main` <- `feature/P3-W8-B2-canonical-serialization`
**Task / Owner:** `SGOD-P3-W08-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `27/12/2026`
**PR State:** **Draft** (giữ `DRAFT_CANONICAL_HASH_SPEC.md` ở trạng thái `DRAFT` cho tới khi B+C thống nhất `23/12`).

## Summary
- Thêm `src/federated/w08_serialization_audit.py`: kiểm toán tương thích C3 (`serialization.py`) vs A2/C2 (`compute_state_dict_sha256` `sgod-torch-bin-v1`) trên 2 frozen checkpoints thực.
- Thêm `tests/federated/test_w08_canonical_serialization.py`: phủ các ca lặp lại, 2 tiến trình độc lập, key order, dtype/shape, endianness, non-finite, empty/malformed, truncated/tampered, metadata/key mismatch, và chứng minh **integrity hash != model poisoning detection**.
- Soạn bản nháp `docs/federated/DRAFT_CANONICAL_HASH_SPEC.md` phục vụ cuộc họp B+C `23/12` (không thay thế code A2/C2/C3 hiện hành).

## Verification & Upstream State
- **Tested base:** `d7d2acf` (trước khi `origin/main` tiến lên `9eef8ec` với PR #41, #44, #45, #46; chưa chạy lại regression trên `9eef8ec`).
- `tests/federated/test_w08_canonical_serialization.py`: **4 passed**
- `tests/federated tests/preprocessing tests/unit/data_validation -q`: **264 passed**
- **Reproduce:** `D:\SGOD\SGOD-B2\.venv-w05\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/federated/test_w08_canonical_serialization.py -q`

## Remaining Blockers & Final Acceptance Limitations
- Chờ thống nhất định dạng hash B+C ngày `23/12` và Group C kiểm chứng đọc/ghi trên blockchain ngày `26/12`.
