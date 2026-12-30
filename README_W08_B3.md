# SGOD-P3-W08-B3 — Client Payload Mẫu (Nguyên vẹn / Bị sửa) & Test Hash Client

Artifact W08-B3 (`REQ-07`, `REQ-08`, `REQ-09`) tạo bộ payload G4/C3 mẫu từ checkpoint thật (`checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt`) và kiểm thử xác minh hash phía client trên 5 kịch bản:
- `intact`: Payload C3 và `weights_sha256` nguyên vẹn (`VALID`).
- `tampered_weights`: Sửa giá trị tensor trọng số nhưng giữ nguyên `weights_sha256` cũ (`WEIGHTS_HASH_MISMATCH`).
- `tampered_c3_bytes`: Lật byte trong payload nhị phân C3 (`C3_PAYLOAD_CORRUPTED`).
- `tampered_metadata`: Sửa `num_samples` sau khi chốt `metadata_hash` (`METADATA_MISMATCH`).
- `poisoned_consistent`: Đầu độc trọng số (`scale=-10.0`) rồi tự băm lại đúng `weights_sha256` & C3 (`VALID` ở tầng integrity — minh họa rõ hash không phát hiện model poisoning).

## Cách chạy

```powershell
python -m unittest discover -s tests/w08_b3 -v
python scripts/w08_b3/run_w08_b3_payload_tests.py
```

Kết quả audit được ghi tại `outputs/w08_b3/payload_audit_report.json`.
