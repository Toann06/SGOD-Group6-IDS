"""W08-B1: dựng metadata trực tiếp từ gói G4 (ClientUpdatePackage) đang chạy, thay vì tái tạo từ log CSV.

Ánh xạ theo docs/fl_contract.md §4.2: client_id -> participant_id, weights_sha256 -> weights_hash,
submitted_at_utc -> timestamp. Cần torch (tính lại hash trọng số); hash_metadata.py vẫn không cần torch.

LƯU Ý cho C: weights_hash KHÔNG phải SHA-256 của chuỗi byte `envelope["weights"]`. Đó là digest chuẩn của
state_dict (compute_state_dict_sha256: tiền tố định dạng, key đã sắp xếp, shape, float32 little-endian),
đúng như FLServer đang kiểm tra.
"""
from __future__ import annotations

from typing import Any

from models.w04_a2 import compute_state_dict_sha256

from .hash_metadata import (INVALID, SUPPORTED_SERIALIZATION_VERSIONS, MetadataError, build_metadata)


def metadata_from_update_package(pkg: Any, **optional: Any) -> dict[str, Any]:
    """pkg: ClientUpdatePackage (phía Client trước khi gửi, hoặc phía Server sau decode_client_update).

    optional: dataset_version, data_schema_version, label_mapping_version, training_config_hash.
    Hai phía phải truyền CÙNG giá trị optional thì metadata_hash mới trùng.
    timestamp giữ nguyên chuỗi submitted_at_utc (hash_contract: không tự chuẩn hóa), trùng với adapter của C3.
    """
    recomputed = compute_state_dict_sha256(pkg.updated_state_dict)
    if recomputed != pkg.weights_sha256:
        raise MetadataError(INVALID, "weights_sha256 khai báo không khớp trọng số trong gói")
    return build_metadata(
        task_id=pkg.task_id, model_id=pkg.model_id, model_version=pkg.model_version, round_id=pkg.round_id,
        update_id=pkg.update_id, participant_id=pkg.client_id, weights_hash=recomputed,
        serialization_version=SUPPORTED_SERIALIZATION_VERSIONS[0], num_samples=pkg.num_samples,
        nonce=pkg.nonce, timestamp=pkg.submitted_at_utc, **optional)
