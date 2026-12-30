# SGOD-P3-W09-B2 — Canonical Hash Round-Trip & Malformed Format Audit

**Task:** `SGOD-P3-W09-B2` (`REQ-08`)  
**Owner:** B2 — Huỳnh Nhật Huy  
**Phạm vi & Giả định:** Kiểm toán có giới hạn trên **offline synthetic fixtures** và các frozen checkpoints đã duyệt (`W05-A2`, `W06-A2`) dưới giả định `docs/blockchain/hash_contract.md` (`Draft v0.2`) và `serialization_version="sgod-torch-bin-v1"`. Không khẳng định nghiệm thu tích hợp end-to-end B3/C2/C3 hay blockchain thật; `global/test` và `--final-test` giữ nguyên trạng thái khóa.

## Thành phần bàn giao
- `src/federated/w09_hash_roundtrip_audit.py` — Tái sử dụng `src.federated.serialization`, `models.w05_a2.mlp_model`, `models.w06_a2.sequence_models`, `src.w08_b1.hash_metadata`; tách bạch 4 lớp digest (`weights_hash`, `serializer_checksum_sha256`, `transport_payload_sha256`, `metadata_hash`).
- `tests/federated/test_w09_hash_roundtrip_and_malformed.py` — Kiểm thử round-trip trên 4 frozen checkpoints (`mlp` 23f/22f, `cnn1d` 23f/22f), multi-dtype synthetic fixture, 23 ca payload nhị phân sai (`SerializationError`), 3 cổng semantic (`reorder_state_dict_for_model` mismatch, `NaN`, `Inf`), và 8 ca metadata/hash mismatch (`INVALID_METADATA`, `UNSUPPORTED_HASH_ALGORITHM`, `VERSION_MISMATCH`, `METADATA_MISMATCH`, `INVALID`).
- `results/federated/week09/w09_b2_hash_roundtrip_malformed_audit.json` — Kết quả kiểm toán có cấu trúc.
- `results/federated/week09/w09_b2_test_run.log` — Log chạy kiểm thử `W09-B2`.

## Hướng dẫn tái lập (từ thư mục gốc repository)
```bash
python -m pytest tests/federated/test_w09_hash_roundtrip_and_malformed.py -v
python -c "import json; from pathlib import Path; from src.federated.w09_hash_roundtrip_audit import run_w09_b2_offline_audit; out = Path('results/federated/week09/w09_b2_hash_roundtrip_malformed_audit.json'); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(run_w09_b2_offline_audit('.'), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')"
```
