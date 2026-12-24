# Option 4 Implementation Plan & Test Checklist (Draft — Awaiting Team Approval)

> **Status:** `DRAFT_PENDING_APPROVAL` — Không chỉnh sửa `scripts/w06_run_fl_rounds.py` hoặc `src/integration/fl_e2e_bridge.py` trước khi được **Leader (`@Anh19205`), A1, A2, B1** phê duyệt.

## 1. Mục tiêu & Ranh giới
- Dựng đặc trưng nhân quả 23f (`build_causal_23_and_22_with_segments`) và `seg_starts` **một lần trên luồng `TRAIN` liên tục** (`9,777,415` dòng từ `time_K5_seed42` hoặc hợp nhất `client_0..4` sắp theo `(source_file, source_line)`), sau đó đánh chỉ mục đúng tập `(source_file, source_line)` thuộc về từng client trong `iid_K5_seed42` / `label_K5_a0.5_nsiid_seed42` / `label_K5_a0.5_seed42`.
- Bảo toàn tuyệt đối: `global/val` và `global/test` tách biệt hoàn toàn (zero val/test leakage), cửa sổ chỉ nhìn quá khứ (zero future leakage), giữ nguyên `n_k` và phân bố 5 lớp của B1.

## 2. File dự kiến sửa tối thiểu (khi được duyệt)
1. `src/integration/fl_e2e_bridge.py`:
   - Thêm `IndexedCausalSequenceDataset` (nhận `x_2d_full`, `seg_starts_full`, `train_indices`, `y_client`, `sequence_length=16`).
   - Thêm helper `run_local_indexed_sequence_fit(...)` tái dùng nguyên cơ chế `reorder_sequence_state_dict`, `Weighted CrossEntropy`, `Adam`, `seen_indices` (trả đúng `n_k`).
2. `scripts/w06_run_fl_rounds.py`:
   - Thêm cờ opt-in `--prepartition-train-windows` (mặc định `False` để không phá hành vi cũ).
   - Khi bật cờ + `sequence_model`:
     1. Khớp mỗi dòng `(source_file, source_line)` của `client_0..4` với bảng `(source_file, source_line) -> global_train_idx` dựng trên **chỉ `TRAIN`**.
     2. Giải phóng mảng `streams` thô sau khi build xong `x_train_23_scaled` (`~0.858 GiB`) và `seg_starts` (`~0.073 GiB`) — giảm peak raw RAM xuống **`~1.21 GiB`**.

## 3. Test Checklist bắt buộc trước khi chạy full-scale
- [ ] **Exact Membership & Order Check:** `len(train_indices[k]) == expected_num_samples[k]` và toàn bộ `(source_file, source_line)` khớp 100% với B1 `metadata.csv`, `y_client == y.npy`.
- [ ] **Zero Val/Test Leakage Check:** Assert không có cặp `(source_file, source_line)` nào của `TRAIN` giao với `global/val` hoặc `global/test`.
- [ ] **Zero Future Leakage Check:** Assert mọi cửa sổ `(16, 23)` tại `global_idx` chỉ đọc `[max(seg_starts[global_idx], global_idx-15) .. global_idx]`.
- [ ] **Bit-Exact Window Equivalence:** Với `time_K5_seed42`, `IndexedCausalSequenceDataset` cho tensor `(16, 23)` bit-identical với `CausalSequenceDataset`.
- [ ] **Smoke FL Run (`2` rounds, `iid_K5_seed42`):** Kiểm tra `val_macro_f1` trên `full global/val` **không sụt** (`>= 0.99`), `accepted=1`, `c3_payload_bytes=104340`, peak RAM `< 3 GiB`.
