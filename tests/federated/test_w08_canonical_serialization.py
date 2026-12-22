"""Tests for W08-B2 canonical serialization, compatibility, invalid inputs, and hash-vs-poisoning."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from models.w05_a2.mlp_model import compute_state_dict_sha256, reorder_state_dict_for_model
from src.federated.serialization import SerializationError, deserialize_weights, serialize_weights
from src.federated.w08_serialization_audit import (
    audit_checkpoint_serialization_compatibility,
    audit_cross_contract_compatibility,
    demonstrate_hash_integrity_not_poisoning_resistance,
)


def test_real_w05_a2_checkpoints_c3_and_a2_compatibility() -> None:
    repo = Path(__file__).resolve().parents[2]
    for ckpt in (
        repo / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
        repo / "checkpoints/w05_a2/mlp_b2_baseline_b_22_best.pt",
    ):
        res = audit_checkpoint_serialization_compatibility(ckpt)
        assert res["status"] == "PASS"
        assert res["c3_bytes_deterministic_across_key_order"] is True
        assert res["a2_hash_deterministic_across_key_order"] is True
        assert res["reordered_keys_match"] is True
        assert res["reordered_hash_match"] is True
        assert res["tensor_values_exact"] is True


def test_invalid_corrupted_and_nonfinite_serialization_inputs() -> None:
    sd = OrderedDict([
        ("backbone.0.weight", torch.ones((4, 3), dtype=torch.float32)),
        ("classifier.bias", torch.zeros((2,), dtype=torch.float32)),
    ])
    raw = serialize_weights(dict(sd))

    # Wrong magic
    with pytest.raises(SerializationError):
        deserialize_weights(b"XXXX" + raw[4:])
    # Wrong version
    with pytest.raises(SerializationError):
        deserialize_weights(raw[:4] + b"\x00\x00\x00\x99" + raw[8:])
    # Truncated
    with pytest.raises(SerializationError):
        deserialize_weights(raw[:-1])
    # Tampered byte at end (checksum mismatch)
    tampered = raw[:-1] + bytes([raw[-1] ^ 0xFF])
    with pytest.raises(SerializationError):
        deserialize_weights(tampered)
    # Empty state_dict
    with pytest.raises(SerializationError):
        serialize_weights({})
    # Non-finite values: C3 serializes raw float bytes, A2/C2 semantic gate must still check isfinite()
    nan_sd = OrderedDict([("w", torch.tensor([float("nan")], dtype=torch.float32))])
    restored_nan = deserialize_weights(serialize_weights(dict(nan_sd)))
    assert bool(torch.isnan(restored_nan["w"]).any())
    assert compute_state_dict_sha256(nan_sd) == compute_state_dict_sha256(restored_nan)


def test_hash_integrity_does_not_prevent_poisoning() -> None:
    sd = OrderedDict([
        ("backbone.0.weight", torch.ones((4, 3), dtype=torch.float32)),
        ("classifier.bias", torch.zeros((2,), dtype=torch.float32)),
    ])
    res = demonstrate_hash_integrity_not_poisoning_resistance(sd, poison_scale=-100.0)
    assert res["hashes_differ_from_clean"] is True
    assert res["poison_c3_roundtrip_valid"] is True
    assert res["poison_detected_by_hash_alone"] is False


def test_repeated_cross_process_dtype_shape_endianness_and_metadata_edges() -> None:
    repo = Path(__file__).resolve().parents[2]
    ckpt = repo / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"

    # 1. Repeated serialization of identical state + independent process determinism
    script = (
        "import hashlib; from pathlib import Path; "
        "from models.w05_a2.mlp_model import verify_checkpoint, compute_state_dict_sha256; "
        "from src.federated.serialization import serialize_weights; "
        "m, _ = verify_checkpoint(Path(r'" + str(ckpt) + "'), require_frozen=True, verify_sha256=True); "
        "sd = m.export_canonical_state_dict(); "
        "b1 = serialize_weights(dict(sd)); b2 = serialize_weights(dict(sd)); "
        "assert b1 == b2; "
        "print(hashlib.sha256(b1).hexdigest(), compute_state_dict_sha256(sd))"
    )
    p1 = subprocess.check_output([sys.executable, "-c", script], cwd=str(repo), text=True).strip()
    p2 = subprocess.check_output([sys.executable, "-c", script], cwd=str(repo), text=True).strip()
    assert p1 == p2 and len(p1.split()) == 2

    # 2. Malformed/empty bytes and metadata inconsistency
    for bad_bytes in (b"", b"SGOD", b"SGOD\x00\x00\x00\x01" + b"\x00" * 40):
        with pytest.raises(SerializationError):
            deserialize_weights(bad_bytes)

    # 3. Endianness & dtype/shape round-trip preservation + reorder key mismatch
    sd_mix = OrderedDict([
        ("f32", torch.tensor([[1.25, -2.5]], dtype=torch.float32)),
        ("i64", torch.tensor([42, -7], dtype=torch.int64)),
    ])
    restored = deserialize_weights(serialize_weights(dict(sd_mix)))
    assert restored["f32"].dtype == torch.float32 and restored["f32"].shape == (1, 2)
    assert restored["i64"].dtype == torch.int64 and restored["i64"].shape == (2,)
    assert torch.equal(restored["f32"], sd_mix["f32"])
    assert torch.equal(restored["i64"], sd_mix["i64"])

    with pytest.raises((KeyError, ValueError)):
        reorder_state_dict_for_model(restored, ["f32", "missing_key"])


def test_cross_contract_compatibility_and_golden_vector() -> None:
    sample_gv = {
        "vectors": [
            {
                "id": "A_required_only",
                "input": {
                    "contract_version": "v2",
                    "task_id": "task-demo-001",
                    "model_id": "mlp_baseline",
                    "model_version": "1.0.0",
                    "round_id": 1,
                    "update_id": "task-demo-001-r1-client-01",
                    "participant_id": "client-01",
                    "weights_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "hash_algorithm": "SHA-256",
                    "serialization_version": "sgod-torch-bin-v1",
                    "num_samples": 1000,
                    "nonce": "nonce-1-client-01",
                    "timestamp": "2026-12-04T09:00:00Z",
                    "transaction_id": "ignored-tx-01",
                },
                "canonical_json": "{\"contract_version\":\"v2\",\"hash_algorithm\":\"SHA-256\",\"model_id\":\"mlp_baseline\",\"model_version\":\"1.0.0\",\"nonce\":\"nonce-1-client-01\",\"num_samples\":1000,\"participant_id\":\"client-01\",\"round_id\":1,\"serialization_version\":\"sgod-torch-bin-v1\",\"task_id\":\"task-demo-001\",\"timestamp\":\"2026-12-04T09:00:00Z\",\"update_id\":\"task-demo-001-r1-client-01\",\"weights_hash\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}",
                "metadata_hash": "d43454161f87643977872faeec575a90844a6b079bad69a0435eb52a1c271160",
            }
        ]
    }
    res = audit_cross_contract_compatibility(sample_gv)
    assert res["status"] == "PASS"
    assert res["golden_vectors_checked"] == 1
    classes = {m["classification"] for m in res["compatibility_mapping"]}
    assert {"SEMANTICALLY_EQUIVALENT", "DIFFERENT_HASH_LAYER", "CONTRACT_CONFLICT", "NOT_VERIFIABLE"} <= classes
