"""W09-B1: API hash B -> C. Kiểm một payload (metadata + byte trọng số) với bản ghi đọc từ sổ cái.

Không phụ thuộc loại sổ cái: C tự đọc bản ghi (mô phỏng W08-C3 hoặc chain thật) rồi truyền vào `record`.
Mã trả về theo hash_contract §8.2. VALID chỉ nghĩa là khớp bản đã ghi, KHÔNG nghĩa là trọng số lành tính.
"""
from __future__ import annotations

from typing import Any, Mapping

from models.w04_a2 import compute_state_dict_sha256
from src.federated.serialization import deserialize_weights
from src.w08_b1.hash_metadata import (INVALID, METADATA_MISMATCH, NOT_FOUND, ROUND_MISMATCH, VALID,
                                      compute_metadata_hash, validate_metadata)

API_VERSION = "w09-b1.1"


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
        weights_hash = compute_state_dict_sha256(deserialize_weights(payload))
    except Exception:  # payload hỏng/cụt: từ chối, không để lỗi văng ra ngoài
        return INVALID
    if weights_hash != metadata["weights_hash"] or weights_hash != _field(record, "weights_hash"):
        return INVALID
    if digest != _field(record, "metadata_hash"):
        return METADATA_MISMATCH
    return VALID
