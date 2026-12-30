"""W08-B2: Canonical serialization, cross-implementation compatibility, and hash-vs-poisoning audit (REQ-08)."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from models.w05_a2.mlp_model import (
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    verify_checkpoint,
)
from src.federated.serialization import deserialize_weights, serialize_weights


def audit_checkpoint_serialization_compatibility(
    checkpoint_pt: Path | str,
    checkpoint_meta: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Verify deterministic C3 serialization + A2/C2 hash & key-order compatibility on a real checkpoint."""
    _ = checkpoint_meta  # Verify uses companion .meta.json resolved by verify_checkpoint
    model, meta = verify_checkpoint(Path(checkpoint_pt), require_frozen=True, verify_sha256=True)
    reg_state = model.export_canonical_state_dict()

    # Reversed insertion order must produce identical C3 bytes and identical A2 sgod-torch-bin-v1 hash
    rev_state = OrderedDict(reversed(list(reg_state.items())))
    bytes_reg = serialize_weights(dict(reg_state))
    bytes_rev = serialize_weights(dict(rev_state))
    bytes_deterministic = bytes_reg == bytes_rev

    hash_reg = compute_state_dict_sha256(reg_state)
    hash_rev = compute_state_dict_sha256(rev_state)
    hash_deterministic = (hash_reg == hash_rev == meta["state_dict_sha256"])

    # C3 deserializes in alphabetical key order; C2/A2 requires registration order
    c3_deserialized = deserialize_weights(bytes_reg)
    alpha_keys = list(c3_deserialized.keys())
    reg_keys = list(reg_state.keys())
    reordered = reorder_state_dict_for_model(c3_deserialized, list(reg_state.keys()))
    reordered_keys_match = list(reordered.keys()) == reg_keys
    reordered_hash_match = compute_state_dict_sha256(reordered) == meta["state_dict_sha256"]
    tensor_values_exact = all(torch.equal(reordered[k], reg_state[k]) for k in reg_keys)

    return {
        "status": (
            "PASS"
            if (bytes_deterministic and hash_deterministic and reordered_keys_match and reordered_hash_match and tensor_values_exact)
            else "FAIL"
        ),
        "model_id": meta["model_id"],
        "feature_profile": meta["feature_profile"],
        "model_signature": meta["model_signature"],
        "state_dict_sha256": meta["state_dict_sha256"],
        "c3_payload_bytes_len": len(bytes_reg),
        "c3_bytes_deterministic_across_key_order": bytes_deterministic,
        "a2_hash_deterministic_across_key_order": hash_deterministic,
        "c3_alpha_keys_differ_from_reg_keys": alpha_keys != reg_keys,
        "reordered_keys_match": reordered_keys_match,
        "reordered_hash_match": reordered_hash_match,
        "tensor_values_exact": tensor_values_exact,
    }


def demonstrate_hash_integrity_not_poisoning_resistance(
    state_dict: Mapping[str, torch.Tensor],
    *,
    poison_scale: float = -100.0,
) -> Dict[str, Any]:
    """Demonstrate that a poisoned update can still have 100% valid C3 & A2 hashes."""
    clean_bytes = serialize_weights(dict(state_dict))
    clean_hash = compute_state_dict_sha256(state_dict)

    poisoned = OrderedDict((k, (v.clone() * poison_scale).to(torch.float32)) for k, v in state_dict.items())
    poison_bytes = serialize_weights(dict(poisoned))
    poison_restored = deserialize_weights(poison_bytes)
    poison_hash_computed = compute_state_dict_sha256(poisoned)
    poison_hash_after_c3 = compute_state_dict_sha256(poison_restored)

    return {
        "clean_hash": clean_hash,
        "poison_hash": poison_hash_computed,
        "hashes_differ_from_clean": clean_hash != poison_hash_computed,
        "poison_c3_roundtrip_valid": poison_hash_computed == poison_hash_after_c3,
        "poison_detected_by_hash_alone": False,
        "conclusion": "SHA-256 verifies integrity against transit tampering only; it does NOT detect model poisoning.",
    }


_EXCLUDED_HASH_FIELDS = frozenset({
    "metadata_hash",
    "signature",
    "server_id",
    "transaction_id",
    "received_at",
    "recorded_at",
})


def audit_cross_contract_compatibility(
    golden_vectors_payload: Mapping[str, Any],
) -> Dict[str, Any]:
    """Audit W08-B1 golden vectors and classify cross-contract hash compatibility."""
    verified_vectors: List[Dict[str, Any]] = []
    for vec in golden_vectors_payload.get("vectors", []):
        raw_inp = vec.get("input") or {}
        inp = {k: v for k, v in raw_inp.items() if k not in _EXCLUDED_HASH_FIELDS}
        canonical = json.dumps(inp, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        verified_vectors.append({
            "id": vec.get("id"),
            "canonical_json_exact": canonical == vec.get("canonical_json"),
            "metadata_hash_exact": computed == vec.get("metadata_hash"),
            "serialization_version": inp.get("serialization_version"),
        })

    mapping_table = [
        {
            "pair": "W08-B1 weights_hash vs A2/C2/C3 weights_sha256 (mlp_model)",
            "classification": "SEMANTICALLY_EQUIVALENT",
            "note": "Cùng giá trị SHA-256 sgod-torch-bin-v1 (64 hex); chỉ khác tên trường giữa hash_contract.md (weights_hash) và fl_contract/C3 (weights_sha256).",
        },
        {
            "pair": "A2/C2 compute_state_dict_sha256 vs W08-A2 compute_canonical_weights_sha256",
            "classification": "CONTRACT_CONFLICT",
            "note": "mlp_model giữ thứ tự đăng ký PyTorch (registration order) trong khi w08_a2 dùng sorted(keys). Cần reorder/thống nhất khi tái tính ngoài PyTorch Module.",
        },
        {
            "pair": "hash_contract.md §4.4 ví dụ 'v1' vs fl_contract / W08-B1 'sgod-torch-bin-v1'",
            "classification": "CONTRACT_CONFLICT",
            "note": "Cần chốt serialization_version chuẩn là 'sgod-torch-bin-v1' tại cuộc họp B+C 23/12.",
        },
        {
            "pair": "weights_sha256 vs C3 serializer_checksum_sha256",
            "classification": "DIFFERENT_HASH_LAYER",
            "note": "weights_sha256 định danh semantic state_dict; serializer_checksum_sha256 bảo vệ payload nhị phân C3 SGOD v1.",
        },
        {
            "pair": "serializer_checksum_sha256 vs transport payload_sha256",
            "classification": "DIFFERENT_HASH_LAYER",
            "note": "serializer_checksum_sha256 băm [MetaLen][MetaJSON][TensorBytes]; payload_sha256 băm toàn bộ gói transport G3/G4.",
        },
        {
            "pair": "Group C real Blockchain / Fabric read-write hash",
            "classification": "NOT_VERIFIABLE",
            "note": "Chưa có module/test blockchain thật từ Group C (mốc 26/12).",
        },
    ]

    all_vec_ok = len(verified_vectors) >= 1 and all(
        v["canonical_json_exact"] and v["metadata_hash_exact"] for v in verified_vectors
    )
    return {
        "status": "PASS" if all_vec_ok else "FAIL",
        "golden_vectors_checked": len(verified_vectors),
        "vectors": verified_vectors,
        "compatibility_mapping": mapping_table,
    }
