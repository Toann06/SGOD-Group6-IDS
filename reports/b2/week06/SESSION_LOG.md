# W06-B2 Session Log

- Xác minh `origin/main` tại `3cb37e9` (đã merge PR #52 `P2-W06-B1-noniid-partition-design`), PR #50 vẫn `open`, `draft=False`, `head=875e4f9`, `mergeable_state=clean`.
- Kiểm tra `configs/w06/experiment_config_w06.json`: vẫn là `w06-1.0.0-proposed` (`PROPOSED_PRIMARY`, chưa chốt).
- Dựng worktree tạm `tmp-w06-3cb` từ `3cb37e9`, merge `--no-commit` `feature/P2-W6-B2-class-distribution-experiments`, chạy targeted (`13 passed`) và regression (`263 passed`) trên `.venv-w06-py311`, sau đó gỡ worktree tạm.
- Lưu `results/federated/week06/upstream_integration_3cb37e9.json` và commit/push `186b6b2` lên nhánh nguồn PR `#50`.
- **2026-12-24 (Member Confirmation & Checkpoint Update):**
  - Ghi nhận phản hồi Nhóm A (23/12/2026) xác nhận `W05 MLP 23f` (`frame_2d`, `v1.0.0`) + `A2 train_only_standard_scaler` qua `fl_e2e_bridge.py` (`PR #42`); `CNN 23f` (`PR #60`) là demo candidate; `LSTM` đối chứng; `W06-A3 PR #49` không chốt FL config.
  - Điều tra lệnh kiểm tra trước đó thoát với mã lỗi `1`: nguyên nhân do truy vấn nhầm `client_0\client_manifest.json` thay vì `iid-01\client_manifest.json` (`FileNotFoundError`). Đã xác minh lại thành công bằng `iid-01\client_manifest.json` (exit code 0, raw `hcrl_frame_18` chưa scale) và `models/w05_a2/feature_profiles.py` (linear `(x - mean) / std`, không gọi `log1p`, xác nhận ngữ nghĩa `apply_log1p=False`).
  - Bảo toàn `local_epochs=1` ở trạng thái `PROPOSED` (tách biệt với A2 centralized `epochs=5`), giữ `full/scaled`, `NSIID/pure Dirichlet`, official FL params, official FL logs, GD2 freeze và B+C hash contract ở trạng thái `PENDING`.
  - Cập nhật `CHECKPOINT.json`, `PROGRESS.md`, `NEXT_ACTION.md`, `SESSION_LOG.md` (chưa stage/commit/push). Ghi chú rõ ước lượng scaled runtime `1–2 phút/run` chưa được B2 kiểm chứng cho trọn bộ 50 rounds.
