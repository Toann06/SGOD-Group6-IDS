# PR Draft — SGOD-P3-W08-B2 (REQ-08)

**Title:** `feat(B2): W08 canonical serialization audit, cross-contract mapping, and DRAFT hash spec (SGOD-P3-W08-B2)`
**Target branch:** `main` <- `feature/P3-W8-B2-canonical-serialization`
**Task / Owner:** `SGOD-P3-W08-B2` / B2 (Huỳnh Nhật Huy) | **Deadline:** `27/12/2026`
**PR State:** **Draft** (giữ `DRAFT_CANONICAL_HASH_SPEC.md` và `W08_BC_MEETING_BRIEF_23_12.md` ở trạng thái `DRAFT` cho tới khi B+C thống nhất `23/12`).

## Summary
- Kiểm toán tương thích C3 (`serialization.py`) vs A2/C2 (`compute_state_dict_sha256` `sgod-torch-bin-v1`) trên 2 frozen checkpoints thực và chứng minh **Hash Integrity != Model Poisoning Detection**.
- Thêm `audit_cross_contract_compatibility()` (lọc đúng `_EXCLUDED_HASH_FIELDS` theo `hash_contract.md §4.2.1`): kiểm chứng `6/6` golden vectors trong `W08-B1` (`EXACT_MATCH`), phân loại rõ `SEMANTICALLY_EQUIVALENT` (`weights_hash` vs `weights_sha256`), `DIFFERENT_HASH_LAYER` (`weights_sha256` vs `serializer_checksum_sha256` vs `payload_sha256`), `CONTRACT_CONFLICT` (`"v1"` vs `"sgod-torch-bin-v1"`, registration order vs `sorted(keys)`), và `NOT_VERIFIABLE` (Group C blockchain thật).
- Soạn `docs/federated/W08_BC_MEETING_BRIEF_23_12.md` và cập nhật `docs/federated/DRAFT_CANONICAL_HASH_SPEC.md` (giữ `DRAFT`).

## Verification
- `tests/federated/test_w08_canonical_serialization.py` (`.venv-w06-py311`): **5 passed**.
- `tests/federated tests/preprocessing tests/unit/data_validation -q` (`.venv-w06-py311`): **265 passed**.
- `results/federated/week08/cross_contract_compatibility.json`: `PASS` (`6/6` golden vectors).
