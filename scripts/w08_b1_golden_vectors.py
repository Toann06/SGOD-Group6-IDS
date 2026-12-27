"""W08-B1: sinh results/w08_b1/golden_vectors.json — vector đối chiếu để C cài đặt độc lập và so hash.
Tính bằng json.dumps trực tiếp (KHÔNG dùng thư viện W08) rồi đối chiếu với thư viện."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.w08_b1.hash_metadata import compute_metadata_hash  # noqa: E402

B = dict(contract_version="v2", task_id="task-demo-001", model_id="mlp_baseline", model_version="1.0.0", round_id=1,
         update_id="task-demo-001-r1-client-01", participant_id="client-01", weights_hash="a" * 64, hash_algorithm="SHA-256",
         serialization_version="sgod-torch-bin-v1", num_samples=1000, nonce="nonce-1-client-01", timestamp="2026-12-04T09:00:00Z")
cases = [
    ("A_required_only", "Chỉ các trường bắt buộc", dict(B)),
    ("B_with_optional", "Thêm bốn trường tùy chọn", dict(B, dataset_version="hcrl-partition-w07-1.0.0-rc1/iid_K5_seed42",
        data_schema_version="1.0.0", label_mapping_version="hcrl-5class-v1", training_config_hash="b" * 64)),
    ("C_non_ascii", "Ký tự không phải ASCII không bị escape", dict(B, task_id="nhiệm-vụ-001")),
    ("D_optional_null", "Trường tùy chọn = null KHÁC vắng mặt (so với A)", dict(B, dataset_version=None)),
    ("E_timestamp_offset", "Dạng +00:00 cho hash khác dạng Z (so với A): cần chọn một dạng", dict(B, timestamp="2026-12-04T09:00:00+00:00")),
    ("F_excluded_fields_ignored", "Trường bị loại (signature, server_id, ...) không ảnh hưởng: phải bằng A",
        dict(B, signature="s", server_id="srv", transaction_id="tx", received_at="x", recorded_at="y", metadata_hash="0" * 64)),
]
EXC = {"signature", "server_id", "transaction_id", "received_at", "recorded_at", "metadata_hash"}
out = []
for cid, desc, meta in cases:
    hashed = {k: v for k, v in meta.items() if k not in EXC}
    canon = json.dumps(hashed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    assert h == compute_metadata_hash(meta), cid
    out.append({"id": cid, "description": desc, "input": meta, "canonical_json": canon, "metadata_hash": h})
assert out[5]["metadata_hash"] == out[0]["metadata_hash"]
doc = {"spec": "docs/blockchain/hash_contract.md Draft v0.2, contract_version v2, §4.2/§4.2.1",
       "algorithm": "SHA-256 trên bytes UTF-8 (không BOM) của JSON chuẩn hóa: sort_keys, separators (',', ':'), ensure_ascii=False, cấm NaN/Infinity",
       "status": "DRAFT — cập nhật sau khi B+C thống nhất định dạng hash (23/12)", "vectors": out}
p = ROOT / "results/w08_b1/golden_vectors.json"; p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("đã ghi", p.relative_to(ROOT), [v["id"] + ":" + v["metadata_hash"][:12] for v in out])
