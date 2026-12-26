"""In-memory permissioned simulator for recording and reading FL update hashes.

This module is a local contract mock. It does not implement a blockchain,
consensus, cryptographic identities, or durable storage.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from models.w04_a2.mlp_baseline import compute_state_dict_sha256
from src.fl.contracts import ClientUpdatePackage

CONTRACT_VERSION = "v2"
HASH_ALGORITHM = "SHA-256"
SERIALIZATION_VERSION = "sgod-torch-bin-v1"

REQUIRED_FIELDS = frozenset(
    {
        "contract_version",
        "task_id",
        "model_id",
        "model_version",
        "round_id",
        "update_id",
        "participant_id",
        "weights_hash",
        "hash_algorithm",
        "serialization_version",
        "num_samples",
        "nonce",
        "timestamp",
    }
)
OPTIONAL_FIELDS = frozenset(
    {
        "dataset_version",
        "data_schema_version",
        "label_mapping_version",
        "training_config_hash",
    }
)
EXCLUDED_FIELDS = frozenset(
    {
        "metadata_hash",
        "signature",
        "server_id",
        "transaction_id",
        "received_at",
        "recorded_at",
    }
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


class ContractValidationError(ValueError):
    """Raised when metadata does not satisfy the current draft contract."""


class PermissionDeniedError(PermissionError):
    """Raised when a ledger caller or participant is not allowlisted."""


class DuplicateUpdateError(ValueError):
    """Raised when an update identity or nonce is reused with new content."""


@dataclass(frozen=True)
class HashRecord:
    """Immutable view of a simulated ledger record."""

    transaction_id: str
    metadata_hash: str
    canonical_metadata_json: str
    recorded_at_utc: str

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a fresh metadata object so callers cannot mutate the record."""
        return json.loads(self.canonical_metadata_json)


def canonical_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Validate metadata and return only fields covered by contract v2."""
    if not isinstance(metadata, Mapping):
        raise ContractValidationError("METADATA_MUST_BE_A_MAPPING")

    unsupported = set(metadata) - REQUIRED_FIELDS - OPTIONAL_FIELDS - EXCLUDED_FIELDS
    if unsupported:
        raise ContractValidationError(
            f"UNSUPPORTED_METADATA_FIELDS:{','.join(sorted(map(str, unsupported)))}"
        )

    canonical = {
        key: value
        for key, value in metadata.items()
        if key in REQUIRED_FIELDS or key in OPTIONAL_FIELDS
    }
    missing = REQUIRED_FIELDS - canonical.keys()
    if missing:
        raise ContractValidationError(
            f"MISSING_REQUIRED_METADATA_FIELDS:{','.join(sorted(missing))}"
        )

    if canonical["contract_version"] != CONTRACT_VERSION:
        raise ContractValidationError("UNSUPPORTED_CONTRACT_VERSION")
    if canonical["hash_algorithm"] != HASH_ALGORITHM:
        raise ContractValidationError("UNSUPPORTED_HASH_ALGORITHM")
    if canonical["serialization_version"] != SERIALIZATION_VERSION:
        raise ContractValidationError("UNSUPPORTED_SERIALIZATION_VERSION")

    string_fields = REQUIRED_FIELDS - {
        "round_id",
        "num_samples",
    }
    for field in string_fields:
        value = canonical[field]
        if not isinstance(value, str) or not value.strip():
            raise ContractValidationError(f"INVALID_METADATA_FIELD:{field}")

    for field in OPTIONAL_FIELDS:
        if field not in canonical or canonical[field] is None:
            continue
        value = canonical[field]
        if not isinstance(value, str) or not value.strip():
            raise ContractValidationError(f"INVALID_METADATA_FIELD:{field}")

    if not _SHA256_RE.fullmatch(canonical["weights_hash"]):
        raise ContractValidationError("INVALID_WEIGHTS_HASH")
    training_config_hash = canonical.get("training_config_hash")
    if training_config_hash is not None and not _SHA256_RE.fullmatch(
        training_config_hash
    ):
        raise ContractValidationError("INVALID_TRAINING_CONFIG_HASH")

    round_id = canonical["round_id"]
    if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
        raise ContractValidationError("INVALID_ROUND_ID")
    num_samples = canonical["num_samples"]
    if (
        isinstance(num_samples, bool)
        or not isinstance(num_samples, int)
        or num_samples <= 0
    ):
        raise ContractValidationError("INVALID_NUM_SAMPLES")

    timestamp = canonical["timestamp"]
    try:
        parsed_timestamp = datetime.fromisoformat(
            timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp
        )
    except ValueError as exc:
        raise ContractValidationError("INVALID_TIMESTAMP") from exc
    if (
        parsed_timestamp.tzinfo is None
        or parsed_timestamp.utcoffset() != timedelta(0)
    ):
        raise ContractValidationError("TIMESTAMP_MUST_BE_UTC")

    return canonical


def _canonical_json(metadata: Mapping[str, Any]) -> str:
    try:
        return json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ContractValidationError("METADATA_NOT_CANONICAL_JSON") from exc


def metadata_hash(metadata: Mapping[str, Any]) -> str:
    """Return SHA-256 of canonical contract-v2 metadata."""
    canonical = canonical_metadata(metadata)
    payload = _canonical_json(canonical).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def metadata_from_client_update(
    update: ClientUpdatePackage,
    *,
    optional_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map a C2 G4 update to v2 metadata and verify its canonical weights hash.

    The caller must run the active FL model validator before writing to the
    ledger; this adapter independently checks only the advertised weights hash.
    """
    if not isinstance(update, ClientUpdatePackage):
        raise ContractValidationError("INVALID_CLIENT_UPDATE_PACKAGE")

    actual_weights_hash = compute_state_dict_sha256(update.updated_state_dict)
    if actual_weights_hash != update.weights_sha256:
        raise ContractValidationError("WEIGHTS_HASH_MISMATCH")

    metadata: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "task_id": update.task_id,
        "model_id": update.model_id,
        "model_version": update.model_version,
        "round_id": update.round_id,
        "update_id": update.update_id,
        "participant_id": update.client_id,
        "weights_hash": actual_weights_hash,
        "hash_algorithm": HASH_ALGORITHM,
        "serialization_version": SERIALIZATION_VERSION,
        "num_samples": update.num_samples,
        "nonce": update.nonce,
        "timestamp": update.submitted_at_utc,
    }
    if optional_metadata is not None:
        unsupported = set(optional_metadata) - OPTIONAL_FIELDS
        if unsupported:
            raise ContractValidationError(
                f"INVALID_OPTIONAL_METADATA_FIELDS:{','.join(sorted(map(str, unsupported)))}"
            )
        metadata.update(optional_metadata)
    return canonical_metadata(metadata)


class PermissionedHashLedger:
    """In-memory permissioned ledger mock with replay and tamper checks."""

    def __init__(
        self,
        *,
        authorized_writers: Collection[str],
        authorized_participants: Mapping[str, Collection[str]],
        authorized_readers: Collection[str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._writers = self._validated_id_set(authorized_writers, "writer")
        self._readers = self._validated_id_set(
            authorized_readers if authorized_readers is not None else authorized_writers,
            "reader",
        )
        self._participants = {
            task_id: self._validated_id_set(participants, "participant")
            for task_id, participants in authorized_participants.items()
        }
        if any(not isinstance(task_id, str) or not task_id.strip() for task_id in self._participants):
            raise ValueError("INVALID_TASK_ALLOWLIST")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._records: dict[tuple[str, str], HashRecord] = {}
        self._nonces: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._round_updates: dict[tuple[str, int, str], tuple[str, str]] = {}

    @staticmethod
    def _validated_id_set(values: Collection[str], label: str) -> frozenset[str]:
        if isinstance(values, str):
            raise ValueError(f"{label.upper()}_ALLOWLIST_MUST_BE_A_COLLECTION")
        normalized = frozenset(values)
        if not normalized or any(
            not isinstance(value, str) or not value.strip() for value in normalized
        ):
            raise ValueError(f"INVALID_{label.upper()}_ALLOWLIST")
        return normalized

    @property
    def record_count(self) -> int:
        """Number of unique records held by this simulator instance."""
        return len(self._records)

    def write_hash(
        self, caller_id: str, metadata: Mapping[str, Any]
    ) -> HashRecord:
        """Record a hash; exact retries return the original simulated receipt."""
        if caller_id not in self._writers:
            raise PermissionDeniedError("WRITER_NOT_AUTHORIZED")

        canonical = canonical_metadata(metadata)
        task_id = canonical["task_id"]
        participant_id = canonical["participant_id"]
        if participant_id not in self._participants.get(task_id, frozenset()):
            raise PermissionDeniedError("PARTICIPANT_NOT_AUTHORIZED")

        canonical_json = _canonical_json(canonical)
        digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        identity = (task_id, canonical["update_id"])
        existing = self._records.get(identity)
        if existing is not None:
            if existing.canonical_metadata_json == canonical_json:
                return existing
            raise DuplicateUpdateError("DUPLICATE_UPDATE_CONFLICT")

        nonce_key = (task_id, participant_id, canonical["nonce"])
        if nonce_key in self._nonces:
            raise DuplicateUpdateError("NONCE_REUSE")

        round_participant = (
            task_id,
            canonical["round_id"],
            participant_id,
        )
        if round_participant in self._round_updates:
            raise DuplicateUpdateError("DUPLICATE_CLIENT_UPDATE")

        recorded_at = self._clock()
        if (
            not isinstance(recorded_at, datetime)
            or recorded_at.tzinfo is None
            or recorded_at.utcoffset() != timedelta(0)
        ):
            raise ValueError("LEDGER_CLOCK_MUST_RETURN_UTC_DATETIME")

        transaction_id = f"simtx-{len(self._records) + 1:08d}"
        record = HashRecord(
            transaction_id=transaction_id,
            metadata_hash=digest,
            canonical_metadata_json=canonical_json,
            recorded_at_utc=recorded_at.isoformat().replace("+00:00", "Z"),
        )
        self._records[identity] = record
        self._nonces[nonce_key] = identity
        self._round_updates[round_participant] = identity
        return record

    def read_hash(
        self, caller_id: str, *, task_id: str, update_id: str
    ) -> HashRecord | None:
        """Read a simulated record by the contract's task-scoped update ID."""
        if caller_id not in self._readers:
            raise PermissionDeniedError("READER_NOT_AUTHORIZED")
        return self._records.get((task_id, update_id))

    def verify_metadata(
        self, caller_id: str, metadata: Mapping[str, Any]
    ) -> bool:
        """Check candidate metadata against the stored canonical metadata hash."""
        canonical = canonical_metadata(metadata)
        record = self.read_hash(
            caller_id,
            task_id=canonical["task_id"],
            update_id=canonical["update_id"],
        )
        if record is None:
            return False
        canonical_json = _canonical_json(canonical)
        candidate_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        return (
            candidate_hash == record.metadata_hash
            and canonical_json == record.canonical_metadata_json
        )
