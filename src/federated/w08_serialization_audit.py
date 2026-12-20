"""W08-B2: Canonical serialization, cross-implementation compatibility, and hash-vs-poisoning audit (REQ-08)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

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
