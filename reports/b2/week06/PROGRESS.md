# W06-B2 Progress & Session Summary

- **Task:** SGOD-P2-W06-B2 (`REQ-05`)
- **Branch:** `feature/P2-W6-B2-class-distribution-experiments` (pushed `186b6b2`, PR `#50` Open/Ready for review/`APPROVED` on `875e4f9`; có cập nhật checkpoint cục bộ chưa commit)
- **Latest observed `origin/main`:** `c66d4e6fcfe3c1bd7ebc21054abec5c9df9c5bb6` (đã merge PR `#59` `W06-B3`)
- **Status:** Đã ghi nhận phản hồi xác nhận từ Nhóm A (23/12/2026) và bằng chứng tương thích repository cho baseline `W05 MLP 23f` + `A2 train-only StandardScaler`. Chưa khóa cấu hình FL chính thức; chưa chạy official experiments.

## Phân tách rõ: Member-Confirmed vs Officially Approved
- **Member-Confirmed (Nhóm A, đã kiểm chứng tương thích repo):**
  - `FLServer` trên `main` dùng `W05 MLPBaseline 23f` (`frame_2d`), checkpoint `checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt` (`v1.0.0`, `hidden_dims=[128, 64]`, `LayerNorm`, `ReLU`, `dropout=0.2`, `checkpoint_frozen=true`).
  - Bridge `src/integration/fl_e2e_bridge.py` (`PR #42`) nhận raw `hcrl_frame_18` từ B2 (`iid-01/client_manifest.json`: chưa scale) và chuẩn hóa **đúng 1 lần** bằng `scaler_stats` (`train_only_standard_scaler`, 23 phần tử `mean`/`std`, `models/w05_a2/feature_profiles.py` không gọi `log1p` — xác nhận ngữ nghĩa `apply_log1p=False`), không thấy double scaling hay fit scaler trên val/test trong code bridge đã kiểm tra (chưa tái kiểm chứng độc lập quá trình fit `scaler_stats` gốc của A2 trên split train).
  - Tham chiếu centralized A2 (`epochs=5`, `batch_size=512`, `lr=0.001`, Weighted CE `preserve_raw_nk`, `seeds=[42, 43, 44]`) chỉ để tạo `W0`. `W06 CNN 23f` (`sequence_3d L=16`, `PR #60`) là demo candidate chờ Mentor/Nhóm trưởng; `LSTM` chỉ đối chứng; `W06-A3 PR #49` không chốt FL config.
- **Pending Official Approval / External Dependency (chưa khóa):**
  - `local_epochs=1` vẫn là **PROPOSED** (không tự đổi sang `epochs=5`).
  - `full-scale` vs `scaled`, `NSIID` vs pure Dirichlet, các tham số FL chính thức (`rounds`, `batch_size`, `lr`, `min_fit_clients`, `init`, `seeds`, `D-02`, `D-05`, `DEC-002..009`), official W06 FL logs từ B3/C2, GD2 freeze (`PR #53`, `#60`), và official B+C hash contract (`Draft v0.2`).
  - **Lưu ý runtime:** Ước lượng `1–2 phút/run` cho bản scaled (từ tài liệu B1) **chưa được B2 kiểm chứng** cho trọn bộ cấu hình 50 rounds.

## Verified Results & Prior Exit-Code-1 Resolution
- **Exit code 1 đã xử lý xong:** Lệnh kiểm tra trước đó tìm nhầm `...\iid_K5_seed42\client_0\client_manifest.json` (`FileNotFoundError`) thay vì `iid-01\client_manifest.json`. Lệnh kế tiếp (exit code 0) và kiểm tra `models/w05_a2/feature_profiles.py` đã xác nhận đầy đủ tính raw 18f và công thức linear `(x - mean) / std` không có `log1p`.
- `upstream_integration_3cb37e9.json`: `13 passed`, `263 passed` trên `3cb37e9` + Python `3.11.9`.
- `upstream_integration_5825ddc.json`: CNN/LSTM `sequence_3d` chưa tương thích với `FLServer` (`frame_2d`).
- `preliminary_core3_fl_smoke.json`: `PASS` 3/3 core scenarios (`PRELIMINARY_NOT_OFFICIAL_ACCEPTANCE`).
