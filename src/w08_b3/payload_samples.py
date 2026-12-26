"""W08-B3: Generate intact/tampered client weight payloads and verify client hashes."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

from models.w05_a2.mlp_model import (
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    verify_checkpoint,
)
from src.federated.serialization import SerializationError, serialize_weights
from src.fl.contracts import ClientUpdatePackage
from src.fl.transport import decode_client_update, encode_client_update


def compute_payload_sha256(payload_bytes: bytes) -> str:
    """Compute SHA-256 hex digest of raw C3 serialized bytes."""
    return hashlib.sha256(payload_bytes).hexdigest()


def compute_envelope_metadata_hash(envelope: dict[str, Any]) -> str:
    """Compute canonical SHA-256 of client update metadata fields (excluding raw weights)."""
    meta = {
        "task_id": envelope["task_id"],
        "round_id": envelope["round_id"],
        "client_id": envelope["client_id"],
        "update_id": envelope["update_id"],
        "model_id": envelope["model_id"],
        "model_version": envelope["model_version"],
        "model_signature": envelope["model_signature"],
        "num_samples": envelope["num_samples"],
        "weights_sha256": envelope["weights_sha256"],
        "nonce": envelope["nonce"],
    }
    canonical = json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_base_client_envelope(
    checkpoint_path: str | Path,
    *,
    task_id: str = "sgod-w08-b3-client-hash",
    round_id: int = 1,
    client_id: str = "iid-01",
    num_samples: int = 194842,
    nonce: str = "nonce-w08-r1-c0",
) -> tuple[dict[str, Any], list[str]]:
    """Build a valid G4 client update envelope from a frozen A2 checkpoint."""
    model, meta = verify_checkpoint(Path(checkpoint_path), require_frozen=True, verify_sha256=True)
    reg_state = model.export_canonical_state_dict()
    reg_keys = list(reg_state.keys())
    weights_sha256 = compute_state_dict_sha256(reg_state)

    pkg = ClientUpdatePackage(
        task_id=task_id,
        round_id=round_id,
        client_id=client_id,
        update_id=f"{task_id}-r{round_id}-{client_id}",
        model_id=str(meta["model_id"]),
        model_version=str(meta["model_version"]),
        model_signature=str(meta["model_signature"]),
        updated_state_dict=dict(reg_state),
        num_samples=num_samples,
        weights_sha256=weights_sha256,
        nonce=nonce,
        local_metrics={"train_loss": 0.0412},
    )
    envelope = encode_client_update(pkg)
    return envelope, reg_keys


def create_payload_scenarios(
    base_envelope: dict[str, Any],
    reg_keys: list[str],
) -> dict[str, dict[str, Any]]:
    """Create 5 test scenarios: intact, tampered_weights, tampered_c3_bytes, tampered_metadata, poisoned_consistent."""
    expected_meta_hash = compute_envelope_metadata_hash(base_envelope)
    expected_payload_sha256 = compute_payload_sha256(base_envelope["weights"])

    # 1. Intact
    intact = copy.deepcopy(base_envelope)

    # 2. Tampered weights (re-encoded into valid C3 bytes, but claimed weights_sha256 kept stale)
    tampered_w = copy.deepcopy(base_envelope)
    decoded_w = decode_client_update(tampered_w)
    first_key = reg_keys[0]
    mod_state = OrderedDict(
        (k, (v.clone() + 0.5).to(torch.float32) if k == first_key else v.clone())
        for k, v in reorder_state_dict_for_model(decoded_w.updated_state_dict, reg_keys).items()
    )
    tampered_w["weights"] = serialize_weights(dict(mod_state))

    # 3. Tampered C3 bytes (flip 1 bit near the end of serialized payload)
    tampered_b = copy.deepcopy(base_envelope)
    raw = bytearray(tampered_b["weights"])
    raw[-1] ^= 0xFF
    tampered_b["weights"] = bytes(raw)

    # 4. Tampered metadata (num_samples changed without updating expected metadata hash)
    tampered_m = copy.deepcopy(base_envelope)
    tampered_m["num_samples"] = int(tampered_m["num_samples"]) + 100

    # 5. Poisoned but consistent (attacker poisons weights AND recomputes weights_sha256 + metadata)
    poisoned = copy.deepcopy(base_envelope)
    decoded_p = decode_client_update(poisoned)
    poison_state = OrderedDict(
        (k, (v.clone() * -10.0).to(torch.float32))
        for k, v in reorder_state_dict_for_model(decoded_p.updated_state_dict, reg_keys).items()
    )
    poisoned["weights"] = serialize_weights(dict(poison_state))
    poisoned["weights_sha256"] = compute_state_dict_sha256(poison_state)

    return {
        "intact": {
            "envelope": intact,
            "expected_metadata_hash": expected_meta_hash,
            "expected_payload_sha256": expected_payload_sha256,
            "poisoned_payload": False,
        },
        "tampered_weights": {
            "envelope": tampered_w,
            "expected_metadata_hash": expected_meta_hash,
            "expected_payload_sha256": expected_payload_sha256,
            "poisoned_payload": False,
        },
        "tampered_c3_bytes": {
            "envelope": tampered_b,
            "expected_metadata_hash": expected_meta_hash,
            "expected_payload_sha256": expected_payload_sha256,
            "poisoned_payload": False,
        },
        "tampered_metadata": {
            "envelope": tampered_m,
            "expected_metadata_hash": expected_meta_hash,
            "expected_payload_sha256": expected_payload_sha256,
            "poisoned_payload": False,
        },
        "poisoned_consistent": {
            "envelope": poisoned,
            "expected_metadata_hash": compute_envelope_metadata_hash(poisoned),
            "expected_payload_sha256": compute_payload_sha256(poisoned["weights"]),
            "poisoned_payload": True,
        },
    }


def verify_client_payload_sample(
    envelope: dict[str, Any],
    reg_keys: list[str],
    *,
    expected_metadata_hash: str,
    expected_payload_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify C3 payload integrity, semantic weights_sha256, and metadata hash."""
    actual_payload_sha256 = compute_payload_sha256(envelope["weights"])
    actual_meta_hash = compute_envelope_metadata_hash(envelope)

    try:
        decoded = decode_client_update(envelope)
    except (SerializationError, ValueError) as exc:
        return {
            "valid": False,
            "reason": "C3_PAYLOAD_CORRUPTED",
            "detail": str(exc),
            "c3_decode_ok": False,
            "weights_hash_match": False,
            "metadata_hash_match": actual_meta_hash == expected_metadata_hash,
            "payload_sha256": actual_payload_sha256,
            "claimed_weights_sha256": envelope.get("weights_sha256"),
            "recomputed_weights_sha256": None,
        }

    reordered = reorder_state_dict_for_model(decoded.updated_state_dict, reg_keys)
    recomputed_weights_sha256 = compute_state_dict_sha256(reordered)
    weights_match = recomputed_weights_sha256 == envelope.get("weights_sha256")
    meta_match = actual_meta_hash == expected_metadata_hash
    payload_match = (expected_payload_sha256 is None) or (actual_payload_sha256 == expected_payload_sha256)

    if not weights_match:
        reason = "WEIGHTS_HASH_MISMATCH"
        valid = False
    elif not meta_match:
        reason = "METADATA_MISMATCH"
        valid = False
    elif not payload_match:
        reason = "TRANSPORT_PAYLOAD_SHA256_MISMATCH"
        valid = False
    else:
        reason = "VALID"
        valid = True

    return {
        "valid": valid,
        "reason": reason,
        "c3_decode_ok": True,
        "weights_hash_match": weights_match,
        "metadata_hash_match": meta_match,
        "payload_hash_match": payload_match,
        "payload_bytes_len": len(envelope["weights"]),
        "payload_sha256": actual_payload_sha256,
        "claimed_weights_sha256": envelope.get("weights_sha256"),
        "recomputed_weights_sha256": recomputed_weights_sha256,
        "metadata_hash": actual_meta_hash,
    }
