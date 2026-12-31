"""W09-B1: API hash B -> C. Kiểm một payload (metadata + byte trọng số) với bản ghi đọc từ sổ cái.

Không phụ thuộc loại sổ cái: C tự đọc bản ghi (mô phỏng W08-C3 hoặc chain thật) rồi truyền vào `record`.
Mã trả về theo hash_contract §8.2. VALID chỉ nghĩa là khớp bản đã ghi, KHÔNG nghĩa là trọng số lành tính.
"""
from __future__ import annotations

from typing import Any, Mapping

import torch

from models.w04_a2 import compute_state_dict_sha256
from src.federated.serialization import deserialize_weights
from src.w08_b1.hash_metadata import (INVALID, INVALID_METADATA, METADATA_MISMATCH, NOT_FOUND, ROUND_MISMATCH, VALID,
                                      compute_metadata_hash, validate_metadata)

API_VERSION = "w09-b1.2"


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name)
    value = getattr(record, name, None)
    if value is None:  # HashRecord của W08-C3 để weights_hash trong record.metadata
        value = (getattr(record, "metadata", None) or {}).get(name)
    return value


def verify_payload(metadata: Mapping[str, Any], payload: bytes, record: Any, *, expected_round: int,
                   expected_model_id: str, expected_model_version: str) -> str:
    """record: dict, hoặc HashRecord của W08-C3, có weights_hash và metadata_hash; None nếu sổ cái không có."""
    if not isinstance(metadata, Mapping):
        return INVALID_METADATA
    status, _ = validate_metadata(metadata)
    if status != VALID:
        return status
    digest = compute_metadata_hash(metadata)
    if metadata.get("metadata_hash", digest) != digest:
        return METADATA_MISMATCH
    if record is None:
        return NOT_FOUND
    if metadata["round_id"] != expected_round:
        return ROUND_MISMATCH
    if (metadata["model_id"], metadata["model_version"]) != (expected_model_id, expected_model_version):
        return METADATA_MISMATCH
    try:
        state = deserialize_weights(payload)
        # Canonical hash casts to float32; reject non-FL dtypes before hashing.
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all().item()
               for t in state.values()):
            return INVALID
        weights_hash = compute_state_dict_sha256(state)
    except Exception:  # payload hỏng/cụt: từ chối, không để lỗi văng ra ngoài
        return INVALID
    if weights_hash != metadata["weights_hash"] or weights_hash != _field(record, "weights_hash"):
        return INVALID
    if digest != _field(record, "metadata_hash"):
        return METADATA_MISMATCH
    return VALID


def verify_package_binding(metadata: Mapping[str, Any], package: Any, *, expected_task_id: str,
                           expected_round: int, expected_model_id: str,
                           expected_model_version: str) -> str:
    """Bind v2 metadata to the decoded G4 package and the active FL round.

    Call before committing to a ledger; not a substitute for verify_payload or
    FLServer's tensor/model-signature validation. Timestamp is compared verbatim.
    """
    if not isinstance(metadata, Mapping):
        return INVALID_METADATA
    status, _ = validate_metadata(metadata)
    if status != VALID:
        return status
    if metadata.get("metadata_hash", compute_metadata_hash(metadata)) != compute_metadata_hash(metadata):
        return METADATA_MISMATCH
    if metadata["round_id"] != expected_round or package.round_id != expected_round:
        return ROUND_MISMATCH
    if (metadata["task_id"], metadata["model_id"], metadata["model_version"]) != (
            expected_task_id, expected_model_id, expected_model_version):
        return METADATA_MISMATCH
    fields = {"task_id": "task_id", "round_id": "round_id", "model_id": "model_id",
              "model_version": "model_version", "update_id": "update_id",
              "participant_id": "client_id", "num_samples": "num_samples",
              "nonce": "nonce", "timestamp": "submitted_at_utc", "weights_hash": "weights_sha256"}
    for key, attr in fields.items():
        value = getattr(package, attr, None)
        if type(value) is not type(metadata[key]) or value != metadata[key]:
            return INVALID if key == "weights_hash" else METADATA_MISMATCH
    return VALID
