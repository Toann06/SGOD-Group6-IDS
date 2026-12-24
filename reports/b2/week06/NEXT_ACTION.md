# W06-B2 Next Action

1. **Không** lấy việc merge PR `#50` làm điều kiện tiên quyết để chạy thực nghiệm. Khi cấu hình FL chính thức được phê duyệt, chạy thực nghiệm trực tiếp trong worktree cô lập `D:\SGOD\worktrees\w06` (bằng `.venv-w06-py311`, Python `3.11.9`, `torch==2.6.0+cpu`, checkpoint `mlp_b2_baseline_a_23_best.pt`, `scaler_stats` từ A2).
2. Chờ xác nhận/khóa chính thức các mục còn mở:
   - **Nhóm trưởng (Ánh) / B3 (Duy) / C2 (Nam):** chốt `full-scale` vs `scaled`, `NSIID` (`label_K5_a0.5_nsiid_seed42`) vs pure Dirichlet (`label_K5_a0.5_seed42`), các tham số FL chính thức (bao gồm `local_epochs=1` đang ở trạng thái đề xuất), và lịch bàn giao official W06 FL logs.
   - **GD2 / W07 & B+C / W08:** theo dõi chốt `FROZEN` cho `PR #53` / `PR #60` (`25/12`) và official B+C `hash_contract.md` (đang `Draft v0.2`).
3. Chỉ stage/commit/push các cập nhật checkpoint cục bộ này khi có phê duyệt Git từ user.
