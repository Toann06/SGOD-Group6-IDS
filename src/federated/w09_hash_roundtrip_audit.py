"""W09-B2: Canonical hash round-trip consistency and malformed-format audit (REQ-08).

Bounded offline audit under Draft v0.2 contract assumptions.
Does NOT invent a new serialization version, duplicate C3's serializer,
implement B3 client/C2 server/C3 ledger integration, or unlock global/test.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from models.w05_a2.mlp_model import (
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    verify_checkpoint as verify_mlp_checkpoint,
)
from models.w06_a2.sequence_models import (
    verify_checkpoint as verify_sequence_checkpoint,
)
from src.federated.serialization import (
    FORMAT_VERSION,
    MAGIC_HEADER,
    SerializationError,
    deserialize_weights,
    serialize_weights,
)
from src.w08_b1.hash_metadata import (
    INVALID,
    INVALID_METADATA,
    METADATA_MISMATCH,
    UNSUPPORTED_HASH_ALGORITHM,
    VALID,
    VERSION_MISMATCH,
    MetadataError,
    MockLedger,
    build_metadata,
    canonical_metadata_bytes,
    compute_metadata_hash,
    validate_metadata,
    verify_update,
)

CONTRACT_ASSUMPTIONS: Dict[str, Any] = {
    "hash_contract_status": "Draft v0.2 (UNRESOLVED_OFFICIAL_LOCK)",
    "contract_version": "v2",
    "hash_algorithm": "SHA-256",
    "serialization_version": "sgod-torch-bin-v1",
    "integration_scope": "BOUNDED_OFFLINE_FIXTURES_ONLY",
    "note": (
        "Audit runs under Draft v0.2 + sgod-torch-bin-v1 assumptions; "
        "does not assert B3/C2/C3 end-to-end integration acceptance."
    ),
}

_HEADER_STRUCT = struct.Struct(">4sI32sI")


def extract_c3_header_info(payload: bytes) -> Dict[str, Any]:
    """Extract C3 SGOD v1 header fields and transport SHA-256 without duplicating deserialization."""
    if len(payload) < _HEADER_STRUCT.size:
        raise SerializationError(f"Payload too short for SGOD header ({len(payload)} < {_HEADER_STRUCT.size}).")
    magic, version, checksum_bytes, metadata_len = _HEADER_STRUCT.unpack_from(payload, 0)
    return {
        "magic": magic.decode("ascii", errors="replace"),
        "format_version": version,
        "serializer_checksum_sha256": checksum_bytes.hex(),
        "metadata_len": metadata_len,
        "transport_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "payload_bytes_len": len(payload),
    }


def _check_all_tensors_finite(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """Semantic finiteness gate for float tensors (NaN/Inf are rejected before FL aggregation)."""
    for tensor in state_dict.values():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            return False
    return True


def _build_malformed_sgod_payload(
    meta_obj: Any,
    tensor_bytes: bytes = b"\x00\x00\x80\x3f",
    *,
    magic: bytes = MAGIC_HEADER,
    header_version: int = FORMAT_VERSION,
    raw_meta_bytes: Optional[bytes] = None,
    corrupt_checksum: bool = False,
    declared_meta_len: Optional[int] = None,
) -> bytes:
    """Construct controlled malformed SGOD binary payloads for offline negative testing."""
    if raw_meta_bytes is None:
        raw_meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    meta_len = len(raw_meta_bytes) if declared_meta_len is None else declared_meta_len
    hasher = hashlib.sha256()
    hasher.update(struct.pack(">I", len(raw_meta_bytes)))
    hasher.update(raw_meta_bytes)
    hasher.update(tensor_bytes)
    checksum = bytearray(hasher.digest())
    if corrupt_checksum:
        checksum[0] ^= 0xFF
    header = _HEADER_STRUCT.pack(magic, header_version, bytes(checksum), meta_len)
    return header + raw_meta_bytes + tensor_bytes


def audit_state_dict_roundtrip(
    state_dict: Mapping[str, torch.Tensor],
    *,
    model_id: str = "offline_synthetic",
    model_version: str = "1.0.0",
    expected_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify canonical semantic, transport, and metadata hash consistency across C3 serialize/deserialize."""
    reg_keys = list(state_dict.keys())
    reg_state = OrderedDict((k, state_dict[k].detach().cpu().contiguous()) for k in reg_keys)
    rev_state = OrderedDict(reversed(list(reg_state.items())))

    weights_hash_before = compute_state_dict_sha256(reg_state)
    weights_hash_reversed_before = compute_state_dict_sha256(rev_state)

    payload_reg = serialize_weights(dict(reg_state))
    payload_rev = serialize_weights(dict(rev_state))
    header_info = extract_c3_header_info(payload_reg)

    deserialized_alpha = deserialize_weights(payload_reg)
    reordered_after = reorder_state_dict_for_model(deserialized_alpha, reg_keys)
    weights_hash_after = compute_state_dict_sha256(reordered_after)

    meta = build_metadata(
        task_id="w09-b2-offline-audit",
        model_id=model_id,
        model_version=model_version,
        round_id=1,
        update_id=f"w09-b2-{model_id}-r1",
        participant_id="client-01",
        weights_hash=weights_hash_before,
        serialization_version=CONTRACT_ASSUMPTIONS["serialization_version"],
        num_samples=100,
        nonce="w09-b2-offline-nonce-01",
        timestamp="2026-12-28T00:00:00Z",
    )
    meta_bytes = canonical_metadata_bytes(meta)
    meta_roundtrip = json.loads(meta_bytes.decode("utf-8"))
    meta_hash_after = compute_metadata_hash(meta_roundtrip)
    meta_status, _ = validate_metadata(meta_roundtrip)

    tensors_exact = all(
        deserialized_alpha[k].dtype == reg_state[k].dtype
        and deserialized_alpha[k].shape == reg_state[k].shape
        and torch.equal(deserialized_alpha[k], reg_state[k])
        for k in reg_keys
    )
    expected_match = True if expected_weights_sha256 is None else (weights_hash_after == expected_weights_sha256)
    distinct_layers = len({
        weights_hash_before,
        header_info["serializer_checksum_sha256"],
        header_info["transport_payload_sha256"],
        meta["metadata_hash"],
    }) == 4

    passed = (
        weights_hash_before == weights_hash_reversed_before == weights_hash_after
        and payload_reg == payload_rev
        and tensors_exact
        and expected_match
        and meta["metadata_hash"] == meta_hash_after
        and meta_status == VALID
        and distinct_layers
        and _check_all_tensors_finite(reordered_after)
    )

    return {
        "status": "PASS" if passed else "FAIL",
        "model_id": model_id,
        "weights_hash_before": weights_hash_before,
        "weights_hash_after": weights_hash_after,
        "expected_weights_sha256": expected_weights_sha256,
        "serializer_checksum_sha256": header_info["serializer_checksum_sha256"],
        "transport_payload_sha256": header_info["transport_payload_sha256"],
        "metadata_hash": meta["metadata_hash"],
        "distinct_hash_layers": distinct_layers,
        "deterministic_bytes_across_key_order": payload_reg == payload_rev,
        "tensors_exact": tensors_exact,
        "metadata_roundtrip_valid": (meta["metadata_hash"] == meta_hash_after and meta_status == VALID),
    }


def audit_checkpoint_roundtrip(
    checkpoint_pt: Path | str,
    *,
    model_family: str = "mlp",
) -> Dict[str, Any]:
    """Run W09-B2 round-trip hash audit on a real frozen W05/W06 checkpoint."""
    path = Path(checkpoint_pt)
    if model_family == "mlp":
        model, meta = verify_mlp_checkpoint(path, require_frozen=True, verify_sha256=True)
    elif model_family == "sequence":
        model, meta = verify_sequence_checkpoint(path, require_frozen=True, verify_sha256=True)
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")

    reg_state = model.export_canonical_state_dict()
    result = audit_state_dict_roundtrip(
        reg_state,
        model_id=meta["model_id"],
        model_version=str(meta.get("model_version", "1.0.0")),
        expected_weights_sha256=meta["state_dict_sha256"],
    )
    result["checkpoint"] = path.name
    result["feature_profile"] = meta["feature_profile"]
    return result


def audit_malformed_formats() -> Dict[str, Any]:
    """Verify bounded offline handling of malformed binary payloads, semantic edges, and v2 metadata."""
    valid_sd = OrderedDict([
        ("a.weight", torch.tensor([[1.0, -2.0]], dtype=torch.float32)),
        ("b.bias", torch.tensor([0.5], dtype=torch.float32)),
    ])
    valid_bytes = serialize_weights(dict(valid_sd))
    valid_meta_obj = {
        "version": 1,
        "tensors": [{"name": "w", "dtype": "float32", "shape": [1], "byte_length": 4}],
    }

    binary_cases: Sequence[Tuple[str, Callable[[], Any]]] = [
        ("empty_bytes", lambda: deserialize_weights(b"")),
        ("short_header", lambda: deserialize_weights(b"SGOD\x00\x00")),
        ("wrong_magic", lambda: deserialize_weights(b"BAD!" + valid_bytes[4:])),
        ("wrong_version", lambda: deserialize_weights(valid_bytes[:4] + b"\x00\x00\x00\x63" + valid_bytes[8:])),
        ("meta_len_exceeds_payload", lambda: deserialize_weights(
            _build_malformed_sgod_payload(valid_meta_obj, declared_meta_len=999999)
        )),
        ("invalid_utf8_metadata", lambda: deserialize_weights(
            _build_malformed_sgod_payload(None, raw_meta_bytes=b"\xff\xfe\xfd")
        )),
        ("invalid_json_metadata", lambda: deserialize_weights(
            _build_malformed_sgod_payload(None, raw_meta_bytes=b"{bad-json")
        )),
        ("missing_tensors_key", lambda: deserialize_weights(_build_malformed_sgod_payload({"version": 1}))),
        ("meta_version_mismatch", lambda: deserialize_weights(
            _build_malformed_sgod_payload({"version": 2, "tensors": valid_meta_obj["tensors"]})
        )),
        ("zero_tensors_in_metadata", lambda: deserialize_weights(_build_malformed_sgod_payload({"version": 1, "tensors": []}))),
        ("non_dict_tensor_entry", lambda: deserialize_weights(_build_malformed_sgod_payload({"version": 1, "tensors": ["bad"]}))),
        ("negative_byte_length", lambda: deserialize_weights(
            _build_malformed_sgod_payload({"version": 1, "tensors": [{"name": "w", "dtype": "float32", "shape": [1], "byte_length": -4}]})
        )),
        ("unsorted_tensor_names", lambda: deserialize_weights(
            _build_malformed_sgod_payload(
                {
                    "version": 1,
                    "tensors": [
                        {"name": "z", "dtype": "float32", "shape": [1], "byte_length": 4},
                        {"name": "a", "dtype": "float32", "shape": [1], "byte_length": 4},
                    ],
                },
                tensor_bytes=b"\x00" * 8,
            )
        )),
        ("duplicate_tensor_names", lambda: deserialize_weights(
            _build_malformed_sgod_payload(
                {
                    "version": 1,
                    "tensors": [
                        {"name": "a", "dtype": "float32", "shape": [1], "byte_length": 4},
                        {"name": "a", "dtype": "float32", "shape": [1], "byte_length": 4},
                    ],
                },
                tensor_bytes=b"\x00" * 8,
            )
        )),
        ("unsupported_dtype", lambda: deserialize_weights(
            _build_malformed_sgod_payload({"version": 1, "tensors": [{"name": "w", "dtype": "complex64", "shape": [1], "byte_length": 8}]}, tensor_bytes=b"\x00" * 8)
        )),
        ("invalid_negative_shape", lambda: deserialize_weights(
            _build_malformed_sgod_payload({"version": 1, "tensors": [{"name": "w", "dtype": "float32", "shape": [-1], "byte_length": 4}]})
        )),
        ("shape_byte_length_mismatch", lambda: deserialize_weights(
            _build_malformed_sgod_payload({"version": 1, "tensors": [{"name": "w", "dtype": "float32", "shape": [2], "byte_length": 4}]})
        )),
        ("checksum_mismatch", lambda: deserialize_weights(
            _build_malformed_sgod_payload(valid_meta_obj, corrupt_checksum=True)
        )),
        ("truncated_tensor_payload", lambda: deserialize_weights(valid_bytes[:-1])),
        ("trailing_bytes", lambda: deserialize_weights(valid_bytes + b"\x00")),
        ("non_dict_state_dict", lambda: serialize_weights(["not", "a", "dict"])),  # type: ignore[arg-type]
        ("empty_state_dict", lambda: serialize_weights({})),
        ("empty_tensor_name", lambda: serialize_weights({"": torch.ones(1)})),
    ]

    binary_results: List[Dict[str, Any]] = []
    for case_id, fn in binary_cases:
        caught = False
        err_msg = ""
        try:
            fn()
        except SerializationError as exc:
            caught = True
            err_msg = str(exc)
        binary_results.append({"case": case_id, "passed": caught, "error": err_msg})

    # Semantic & key-order gates
    restored = deserialize_weights(valid_bytes)
    reorder_mismatch_caught = False
    try:
        reorder_state_dict_for_model(restored, ["a.weight", "missing.bias"])
    except (KeyError, ValueError):
        reorder_mismatch_caught = True

    nan_sd = OrderedDict([("w", torch.tensor([float("nan")], dtype=torch.float32))])
    inf_sd = OrderedDict([("w", torch.tensor([float("inf")], dtype=torch.float32))])
    nan_rejected_by_semantic_gate = not _check_all_tensors_finite(deserialize_weights(serialize_weights(dict(nan_sd))))
    inf_rejected_by_semantic_gate = not _check_all_tensors_finite(deserialize_weights(serialize_weights(dict(inf_sd))))

    # Metadata v2 malformed cases (W08-B1 contract under Draft v0.2 assumptions)
    base_meta = build_metadata(
        task_id="w09-b2-offline-audit",
        model_id="mlp_baseline",
        model_version="1.0.0",
        round_id=1,
        update_id="w09-b2-r1-c1",
        participant_id="client-01",
        weights_hash="a" * 64,
        serialization_version=CONTRACT_ASSUMPTIONS["serialization_version"],
        num_samples=100,
        nonce="nonce-01",
        timestamp="2026-12-28T00:00:00Z",
    )
    meta_missing = dict(base_meta)
    meta_missing.pop("nonce")
    meta_bad_algo = dict(base_meta, hash_algorithm="MD5")
    meta_bad_ser = dict(base_meta, serialization_version="unknown-v99")
    meta_bad_hex = dict(base_meta, weights_hash="not-a-64-hex-digest")
    meta_bad_ts = dict(base_meta, timestamp="2026-12-28 00:00:00")
    meta_tampered_hash = dict(base_meta, metadata_hash="0" * 64)

    metadata_cases: Sequence[Tuple[str, Dict[str, Any], str]] = [
        ("missing_required_field", meta_missing, INVALID_METADATA),
        ("unsupported_hash_algorithm", meta_bad_algo, UNSUPPORTED_HASH_ALGORITHM),
        ("unsupported_serialization_version", meta_bad_ser, VERSION_MISMATCH),
        ("invalid_weights_hash_hex", meta_bad_hex, INVALID_METADATA),
        ("invalid_timestamp_format", meta_bad_ts, INVALID_METADATA),
    ]
    metadata_results: List[Dict[str, Any]] = []
    for case_id, candidate, expected_code in metadata_cases:
        status, _ = validate_metadata(candidate)
        metadata_results.append({
            "case": case_id,
            "expected": expected_code,
            "actual": status,
            "passed": status == expected_code,
        })

    nan_meta_caught = False
    try:
        canonical_metadata_bytes(dict(base_meta, num_samples=float("nan")))
    except MetadataError as exc:
        nan_meta_caught = exc.code == INVALID_METADATA
    metadata_results.append({
        "case": "nan_in_metadata_json",
        "expected": INVALID_METADATA,
        "actual": INVALID_METADATA if nan_meta_caught else "UNCAUGHT",
        "passed": nan_meta_caught,
    })

    tampered_hash_detected = compute_metadata_hash(meta_tampered_hash) != meta_tampered_hash["metadata_hash"]
    metadata_results.append({
        "case": "tampered_metadata_hash_detected",
        "expected": METADATA_MISMATCH,
        "actual": METADATA_MISMATCH if tampered_hash_detected else VALID,
        "passed": tampered_hash_detected,
    })

    # Recomputed weights_hash mismatch against recorded ledger entry (W08-B1 MockLedger)
    clean_weights_hash = compute_state_dict_sha256(valid_sd)
    ledger = MockLedger()
    recorded_meta = build_metadata(
        task_id="w09-b2-offline-audit",
        model_id="mlp_baseline",
        model_version="1.0.0",
        round_id=1,
        update_id="w09-b2-mismatch-r1-c1",
        participant_id="client-01",
        weights_hash=clean_weights_hash,
        serialization_version=CONTRACT_ASSUMPTIONS["serialization_version"],
        num_samples=100,
        nonce="nonce-mismatch-01",
        timestamp="2026-12-28T00:00:00Z",
    )
    ledger.record(recorded_meta)
    perturbed_sd = OrderedDict(valid_sd)
    perturbed_sd["b.bias"] = perturbed_sd["b.bias"] + 0.01
    perturbed_restored = deserialize_weights(serialize_weights(dict(perturbed_sd)))
    recomputed_perturbed_hash = compute_state_dict_sha256(perturbed_restored)
    mismatch_status = verify_update(recorded_meta, ledger, recomputed_weights_hash=recomputed_perturbed_hash)
    metadata_results.append({
        "case": "weight_tensor_hash_mismatch_after_roundtrip",
        "expected": INVALID,
        "actual": mismatch_status,
        "passed": mismatch_status == INVALID and clean_weights_hash != recomputed_perturbed_hash,
    })

    all_passed = (
        all(r["passed"] for r in binary_results)
        and reorder_mismatch_caught
        and nan_rejected_by_semantic_gate
        and inf_rejected_by_semantic_gate
        and all(r["passed"] for r in metadata_results)
    )
    return {
        "status": "PASS" if all_passed else "FAIL",
        "binary_cases_passed": sum(1 for r in binary_results if r["passed"]),
        "binary_cases_total": len(binary_results),
        "semantic_gates": {
            "reorder_mismatch_caught": reorder_mismatch_caught,
            "nan_rejected_by_semantic_gate": nan_rejected_by_semantic_gate,
            "inf_rejected_by_semantic_gate": inf_rejected_by_semantic_gate,
        },
        "metadata_cases_passed": sum(1 for r in metadata_results if r["passed"]),
        "metadata_cases_total": len(metadata_results),
        "binary_results": binary_results,
        "metadata_results": metadata_results,
    }


def run_w09_b2_offline_audit(repo_root: Path | str) -> Dict[str, Any]:
    """Run complete bounded W09-B2 offline audit across frozen checkpoints and malformed cases."""
    root = Path(repo_root)
    checkpoints = [
        ("mlp", root / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"),
        ("mlp", root / "checkpoints/w05_a2/mlp_b2_baseline_b_22_best.pt"),
        ("sequence", root / "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"),
        ("sequence", root / "checkpoints/w06_a2/cnn1d_b2_baseline_b_22_best.pt"),
    ]
    roundtrip_results = [audit_checkpoint_roundtrip(path, model_family=family) for family, path in checkpoints]
    malformed_results = audit_malformed_formats()
    overall_pass = all(r["status"] == "PASS" for r in roundtrip_results) and malformed_results["status"] == "PASS"
    return {
        "task_id": "SGOD-P3-W09-B2",
        "req": "REQ-08",
        "assumptions": CONTRACT_ASSUMPTIONS,
        "status": "PASS" if overall_pass else "FAIL",
        "roundtrip_checkpoints": roundtrip_results,
        "malformed_audit": malformed_results,
    }
