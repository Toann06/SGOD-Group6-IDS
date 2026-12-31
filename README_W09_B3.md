# SGOD-P3-W09-B3 — Tích hợp Tạo Hash ở FL Client & Gửi Metadata/API cho Server

Artifact W09-B3 (`REQ-07`, `REQ-08`) tích hợp tạo `weights_sha256` + metadata v2 (`metadata_hash`) ngay tại FL client (`src/w08_b1/from_package.py`) và gửi gói `G4` qua Server HTTP API (`POST /fl/submit_update`) để kiểm chứng và tổng hợp trên `FLServer`.

## Cách chạy

```powershell
# 1. Chạy unit tests W09-B3
python -m unittest discover -s tests/w09_b3 -v

# 2. Chạy demo thật client -> HTTP API server trên W06_scaled_subsample_data
python scripts/w09_b3/run_w09_b3_client_hash_api.py --scenario-dir <PATH_TO_iid_K5_seed42>
```

Báo cáo kết quả được ghi tại `outputs/w09_b3/w09_b3_api_report.json`.
