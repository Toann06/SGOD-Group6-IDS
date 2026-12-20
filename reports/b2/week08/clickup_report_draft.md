# ClickUp Report Draft — SGOD-P3-W08-B2 (REQ-08)

- **Trạng thái:** Ready for Review (Implementation) / Pending B+C Alignment (Final Acceptance)
- **Branch:** `feature/P3-W8-B2-canonical-serialization`
- **Đã hoàn thành:**
  1. Kiểm toán C3 vs A2/C2: xác nhận 2 tầng tách biệt có chủ đích (transport payload vs semantic `state_dict` identity), đã qua kiểm chứng trên 2 frozen checkpoints.
  2. Phủ test các ca hợp lệ, bất thường, đa tiến trình độc lập, endianness/dtype/shape, non-finite, truncated/corrupted và chứng minh SHA-256 không chống model poisoning (`4 passed` targeted, `264 passed` regression).
  3. Soạn `docs/federated/DRAFT_CANONICAL_HASH_SPEC.md` cho buổi thống nhất B+C `23/12`.
- **Blockers bên ngoài:**
  - Chờ thống nhất định dạng hash B+C (`23/12`) và Group C kiểm chứng đọc/ghi blockchain (`26/12`).
