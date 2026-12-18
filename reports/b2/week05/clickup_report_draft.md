# ClickUp Weekly Report Draft — SGOD-P2-W05-B2

**Task:** `SGOD-P2-W05-B2` — Prepare local dataloaders on real client partitions & verify label alignment (`REQ-05`)
**Owner:** Huỳnh Nhật Huy (B2) | **Reviewer:** B1 | **Status:** `READY_FOR_REVIEW`

## Kết quả hoàn thành
1. **Materializer tiết kiệm bộ nhớ (`src/federated/client_materializer.py`):** Streaming 1 lượt 5 file raw HCRL qua `open_memmap` theo khóa `0-based` của B1 (`hcrl_frame_18`, `float32`, không nhân đôi `X.npy` cho `binary`).
2. **Kiểm chứng Label Alignment (`src/federated/label_alignment.py`):** Đạt **100%** trên cả `15/15` clients thuộc 3 core scenarios (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`; `9,777,415` dòng/kịch bản, `0` mismatch, `0` leakage/overlap/duplicate; bảo toàn `num_classes=5` cho `label-04` thiếu lớp `rpm`).
3. **PyTorch Local DataLoader (`src/federated/local_dataloader.py`):** `LocalClientDataset` (`mmap_mode="r"`, Windows-safe pickling) & `create_client_dataloader` (`seed` deterministic, `n_k` accounting chính xác).
4. **Kiểm thử & Tài liệu:** `260/260` tests B2 regression PASS (`14.94s`); tài liệu `docs/federated/README_W05_B2.md` & bằng chứng tại `reports/b2/week05/`.

## Blockers / Chờ phối hợp
- 5 kịch bản Dirichlet còn lại của B1 chưa có cục bộ (`NOT_VERIFIABLE`).
- Mốc `17/12` A→B checkpoint/API, `19/12` B+C FL round (`flwr`), và `datetime.UTC` (`Python >= 3.11`) ở upstream A2/A3.
- Các quyết định `DEC-002..009`, `D-02`, `D-05` chờ Mentor xác nhận.
