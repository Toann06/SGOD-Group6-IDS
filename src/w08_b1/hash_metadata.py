"""W08-B1: metadata model/client/round cho hash (đặc tả: docs/blockchain/hash_contract.md Draft v0.2, contract_version "v2").

Phạm vi: dựng và chuẩn hóa metadata, tính metadata_hash (§4.2, §4.2.1), kiểm tra hợp lệ (§8.2) và một sổ cái MÔ PHỎNG
trong bộ nhớ để test. Không phải Blockchain/Fabric thật, không phải bộ tuần tự hóa trọng số (việc của A2/C2/B2).
Chỉ dùng thư viện chuẩn: chạy được không cần torch.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Mapping

CONTRACT_VERSION = "v2"
HASH_ALGORITHM = "SHA-256"
# fl_contract.md ghi "sgod-torch-bin-v1"; hash_contract.md §4.4 ví dụ ghi "v1" -> CHƯA THỐNG NHẤT (xem README, mục mở).
SUPPORTED_SERIALIZATION_VERSIONS = ("sgod-torch-bin-v1",)

REQUIRED_FIELDS = (
    "contract_version", "task_id", "model_id", "model_version", "round_id", "update_id", "participant_id",
    "weights_hash", "hash_algorithm", "serialization_version", "num_samples", "nonce", "timestamp",
)
OPTIONAL_FIELDS = ("dataset_version", "data_schema_version", "label_mapping_version", "training_config_hash")
# hash_contract §4.2.1 mục B: luôn bị loại khỏi đầu vào metadata_hash.
EXCLUDED_FIELDS = ("metadata_hash", "signature", "server_id", "transaction_id", "received_at", "recorded_at")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# ISO-8601 UTC. Dạng khuyến nghị (ví dụ hợp đồng): 2026-12-04T09:00:00Z
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)$")

# Mã trạng thái theo hash_contract §8.2
VALID = "VALID"
INVALID = "INVALID"
NOT_FOUND = "NOT_FOUND"
METADATA_MISMATCH = "METADATA_MISMATCH"
VERSION_MISMATCH = "VERSION_MISMATCH"
DUPLICATE_UPDATE = "DUPLICATE_UPDATE"
NONCE_REUSED = "NONCE_REUSED"
ROUND_MISMATCH = "ROUND_MISMATCH"
INVALID_METADATA = "INVALID_METADATA"
UNSUPPORTED_HASH_ALGORITHM = "UNSUPPORTED_HASH_ALGORITHM"


class MetadataError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


def _is_timestamp(ts: Any) -> bool:
    if not (isinstance(ts, str) and _TS.fullmatch(ts)):
        return False
    try:
        datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return False
    return True


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_input(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Tập trường đưa vào metadata_hash: bắt buộc (phải đủ) + tùy chọn (chỉ khi xuất hiện, kể cả null).
    Mọi trường khác (kể cả EXCLUDED và trường mở rộng ngoài hợp đồng) bị bỏ qua."""
    missing = [f for f in REQUIRED_FIELDS if f not in meta]
    if missing:
        raise MetadataError(INVALID_METADATA, "thiếu trường bắt buộc: " + ", ".join(missing))
    return {k: meta[k] for k in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS) if k in meta}


def canonical_metadata_bytes(meta: Mapping[str, Any]) -> bytes:
    """§4.2: sort_keys, không khoảng trắng, UTF-8 không BOM, ensure_ascii=False, cấm NaN/Infinity."""
    try:
        text = json.dumps(hash_input(meta), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as e:
        if isinstance(e, MetadataError):
            raise
        raise MetadataError(INVALID_METADATA, f"không tuần tự hóa được (NaN/Infinity/kiểu lạ): {e}") from e
    return text.encode("utf-8")


def compute_metadata_hash(meta: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_metadata_bytes(meta))


def normalize_timestamp(ts: str) -> str:
    """Đưa timestamp về dạng khuyến nghị YYYY-MM-DDTHH:MM:SS[.ffffff]Z. Python isoformat() cho '+00:00' nên hai dạng
    cho hai hash khác nhau: phải chọn MỘT dạng trước khi băm (mục mở 23/12)."""
    if not _is_timestamp(ts):
        raise MetadataError(INVALID_METADATA, f"timestamp không phải ISO-8601 UTC: {ts!r}")
    return ts[:-6] + "Z" if ts.endswith("+00:00") else ts


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_metadata(meta: Mapping[str, Any], *, supported_serialization: Iterable[str] = SUPPORTED_SERIALIZATION_VERSIONS
                      ) -> tuple[str, list[str]]:
    """Trả (trạng thái, danh sách vấn đề). Trạng thái là VALID hoặc mã đầu tiên theo thứ tự ưu tiên."""
    problems: list[tuple[str, str]] = []
    missing = [f for f in REQUIRED_FIELDS if f not in meta]
    if missing:
        problems.append((INVALID_METADATA, "thiếu trường bắt buộc: " + ", ".join(missing)))
    g = meta.get
    if "contract_version" in meta and g("contract_version") != CONTRACT_VERSION:
        problems.append((VERSION_MISMATCH, f"contract_version={g('contract_version')!r}, cần {CONTRACT_VERSION!r}"))
    if "hash_algorithm" in meta and g("hash_algorithm") != HASH_ALGORITHM:
        problems.append((UNSUPPORTED_HASH_ALGORITHM, f"hash_algorithm={g('hash_algorithm')!r}"))
    if "serialization_version" in meta and g("serialization_version") not in tuple(supported_serialization):
        problems.append((VERSION_MISMATCH, f"serialization_version={g('serialization_version')!r} không được hỗ trợ"))
    for f in ("task_id", "model_id", "model_version", "update_id", "participant_id", "nonce"):
        if f in meta and not (isinstance(g(f), str) and g(f).strip()):
            problems.append((INVALID_METADATA, f"{f} phải là chuỗi không rỗng"))
    if "round_id" in meta and not (_is_int(g("round_id")) and g("round_id") >= 1):
        problems.append((INVALID_METADATA, "round_id phải là int >= 1 (0 chỉ dành cho snapshot khởi tạo)"))
    if "num_samples" in meta and not (_is_int(g("num_samples")) and g("num_samples") > 0):
        problems.append((INVALID_METADATA, "num_samples phải là int > 0 (cấm bool/float/None)"))
    for f in ("weights_hash", "metadata_hash", "training_config_hash"):
        if f in meta and g(f) is not None and not (isinstance(g(f), str) and _HEX64.fullmatch(g(f))):
            problems.append((INVALID_METADATA, f"{f} phải là 64 ký tự hex thường"))
    if "weights_hash" in meta and g("weights_hash") is None:
        problems.append((INVALID_METADATA, "weights_hash không được null"))
    if "timestamp" in meta and not _is_timestamp(g("timestamp")):
        problems.append((INVALID_METADATA, "timestamp phải là ISO-8601 UTC (Z hoặc +00:00)"))
    if not problems:
        try:
            canonical_metadata_bytes(meta)
        except MetadataError as e:
            problems.append((e.code, e.detail))
    if not problems:
        return VALID, []
    return problems[0][0], [f"{c}: {d}" for c, d in problems]


def build_metadata(*, task_id: str, model_id: str, model_version: str, round_id: int, update_id: str, participant_id: str,
                   weights_hash: str, serialization_version: str, num_samples: int, nonce: str, timestamp: str,
                   dataset_version: str | None = None, data_schema_version: str | None = None,
                   label_mapping_version: str | None = None, training_config_hash: str | None = None,
                   with_metadata_hash: bool = True) -> dict[str, Any]:
    """Dựng một bản ghi Model Update Metadata v2. Trường tùy chọn None thì KHÔNG đưa vào (khác với giá trị null thật)."""
    meta: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION, "task_id": task_id, "model_id": model_id, "model_version": model_version,
        "round_id": round_id, "update_id": update_id, "participant_id": participant_id, "weights_hash": weights_hash,
        "hash_algorithm": HASH_ALGORITHM, "serialization_version": serialization_version, "num_samples": num_samples,
        "nonce": nonce, "timestamp": timestamp,
    }
    for k, v in (("dataset_version", dataset_version), ("data_schema_version", data_schema_version),
                 ("label_mapping_version", label_mapping_version), ("training_config_hash", training_config_hash)):
        if v is not None:
            meta[k] = v
    status, problems = validate_metadata(meta, supported_serialization=(serialization_version,))
    if status != VALID:
        raise MetadataError(status, "; ".join(problems))
    if with_metadata_hash:
        meta["metadata_hash"] = compute_metadata_hash(meta)
    return meta


def config_hash(config: Mapping[str, Any]) -> str:
    """training_config_hash: SHA-256 của JSON chuẩn hóa (cùng quy tắc §4.2) của cấu hình huấn luyện."""
    return sha256_hex(json.dumps(dict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                 allow_nan=False).encode("utf-8"))


@dataclass
class MockLedger:
    """SỔ CÁI MÔ PHỎNG trong bộ nhớ (MOCK) — không phải Blockchain/Fabric. Mục đích: test luồng §7–§8 khi chưa có module C."""
    is_mock: bool = True
    by_update: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    nonces: dict[tuple[str, str, str], str] = field(default_factory=dict)

    def get(self, task_id: str, update_id: str) -> dict[str, Any] | None:
        return self.by_update.get((task_id, update_id))

    def record(self, meta: Mapping[str, Any]) -> None:
        self.by_update[(meta["task_id"], meta["update_id"])] = dict(meta, metadata_hash=compute_metadata_hash(meta))
        self.nonces[(meta["task_id"], meta["participant_id"], meta["nonce"])] = meta["update_id"]


def check_submission(meta: Mapping[str, Any], ledger: MockLedger, *, expected_round: int,
                     allowed_participants: Iterable[str] | None = None) -> str:
    """Luồng §7 bước 9–10 (+ §6.4/§6.5): kiểm tra trước khi ghi. Nếu hợp lệ và mới thì ghi vào sổ cái mô phỏng."""
    status, _ = validate_metadata(meta)
    if status != VALID:
        return status
    if meta["round_id"] != expected_round:
        return ROUND_MISMATCH
    if allowed_participants is not None and meta["participant_id"] not in set(allowed_participants):
        return INVALID_METADATA
    digest = compute_metadata_hash(meta)
    if "metadata_hash" in meta and meta["metadata_hash"] != digest:
        return METADATA_MISMATCH
    prev = ledger.get(meta["task_id"], meta["update_id"])
    if prev is not None:
        same = prev["metadata_hash"] == digest
        return VALID if same else DUPLICATE_UPDATE          # §6.5: gửi lại y hệt -> trả kết quả cũ; khác nội dung -> từ chối
    owner = ledger.nonces.get((meta["task_id"], meta["participant_id"], meta["nonce"]))
    if owner is not None and owner != meta["update_id"]:
        return NONCE_REUSED
    ledger.record(meta)
    return VALID


def verify_update(meta: Mapping[str, Any], ledger: MockLedger, *, recomputed_weights_hash: str) -> str:
    """Luồng §8: so khớp với bản ghi trong sổ cái. recomputed_weights_hash do Server tự tính lại từ trọng số nhận được.
    VALID chỉ nghĩa là 'khớp với nội dung đã ghi nhận', KHÔNG nghĩa là mô hình an toàn (§8.4, §11.1)."""
    rec = ledger.get(meta.get("task_id"), meta.get("update_id"))
    if rec is None:
        return NOT_FOUND
    if rec.get("serialization_version") not in SUPPORTED_SERIALIZATION_VERSIONS:
        return VERSION_MISMATCH
    if rec["weights_hash"] != recomputed_weights_hash:
        return INVALID
    keys = ("task_id", "model_id", "model_version", "round_id", "participant_id", "update_id", "nonce", "num_samples")
    if any(rec.get(k) != meta.get(k) for k in keys):
        return METADATA_MISMATCH
    try:
        digest = compute_metadata_hash(meta)
    except MetadataError as e:
        return e.code
    if rec["metadata_hash"] != digest or meta.get("metadata_hash", digest) != digest:
        return METADATA_MISMATCH
    return VALID
