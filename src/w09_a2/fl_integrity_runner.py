"""SGOD-P3-W09-A2: FL Model Execution with Intact vs Tampered Client Updates (v1.0.0).

Runs real frozen GĐ2 models (1D-CNN 23f and MLP 23f) through the C2 FLServer + C3 binary
serialization (`sgod-torch-bin-v1`) + contract-v2 hash ledger verification gate, comparing:
  1. `no_verify`: bypasses hash/ledger checks before FedAvg (counterfactual baseline).
  2. `layer1_hash_ledger`: enforces C2 UpdateValidator + contract-v2 ledger verification
     (weights_hash, metadata_hash, round_id, model_version, replay/nonce/allowlist).
  3. `three_layer_gate`: combines `layer1_hash_ledger` with W08-A2 Layer 2 (weight-space)
     and Layer 3 (output-space) poisoning probes before FedAvg.

Security boundary disclaimer (ClickUp W09 DoD):
  - Cryptographic hash / ledger verification (Layer 1) detects 100% of transit tampering,
    corrupted payloads, metadata drift, and replay attacks, but CANNOT guarantee benign
    weights when a compromised client signs poisoned weights with a valid hash.
  - When `blockchain.simulator.PermissionedHashLedger` (PR #76) is not yet merged onto
    `main`, `MarkedContractV2Ledger` provides an explicitly marked contract-v2 in-memory
    mock (`ledger_backend="marked_local_mock_v2"`).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from models.w04_a2 import compute_state_dict_sha256
from src.federated.serialization import (
    SerializationError,
    deserialize_weights,
    serialize_weights,
)
from src.fl.aggregation import fedavg
from src.fl.contracts import ClientUpdatePackage
from src.fl.validation import UpdateValidationError, UpdateValidator
from src.w08_a2.weight_impact_probe import (
    CLASS_ORDER_MULTICLASS,
    _flip_single_float32_bit,
    compare_model_outputs,
    compare_state_dicts,
    evaluate_three_layer_decision,
)
from src.w08_b1.hash_metadata import (
    OPTIONAL_FIELDS,
    REQUIRED_FIELDS,
    SUPPORTED_SERIALIZATION_VERSIONS,
    VALID,
    build_metadata,
    canonical_metadata_bytes,
    compute_metadata_hash,
    validate_metadata,
)

EXCLUDED_LEDGER_FIELDS: frozenset[str] = frozenset(
    {
        "metadata_hash",
        "signature",
        "server_id",
        "transaction_id",
        "received_at",
        "recorded_at",
    }
)

MODULE_VERSION = "1.0.0"
SERIALIZATION_VERSION = SUPPORTED_SERIALIZATION_VERSIONS[0]
DEFENSE_MODES: tuple[str, ...] = ("no_verify", "layer1_hash_ledger", "three_layer_gate")

DEFAULT_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    ("intact_all_honest_l1", "intact_baseline", "layer1_hash_ledger"),
    ("intact_all_honest_l123", "intact_baseline", "three_layer_gate"),
    ("transit_bit_flip_lsb_no_verify", "transit_tampering", "no_verify"),
    ("transit_bit_flip_lsb_verified", "transit_tampering", "layer1_hash_ledger"),
    ("transit_bit_flip_exp_no_verify", "transit_tampering", "no_verify"),
    ("transit_bit_flip_exp_verified", "transit_tampering", "layer1_hash_ledger"),
    ("transit_corrupt_payload_verified", "transit_tampering", "layer1_hash_ledger"),
    ("transit_nan_weights_verified", "transit_tampering", "layer1_hash_ledger"),
    ("replay_duplicate_and_nonce_verified", "replay_and_metadata", "layer1_hash_ledger"),
    ("metadata_and_auth_tamper_verified", "replay_and_metadata", "layer1_hash_ledger"),
    ("poison_sign_flip_valid_hash_l1_only", "valid_hash_poisoning", "layer1_hash_ledger"),
    ("poison_sign_flip_valid_hash_l123", "valid_hash_poisoning", "three_layer_gate"),
    ("poison_head_valid_hash_l1_only", "valid_hash_poisoning", "layer1_hash_ledger"),
    ("poison_head_valid_hash_l123", "valid_hash_poisoning", "three_layer_gate"),
)


@dataclass(frozen=True)
class LedgerRecordView:
    """Immutable view of a stored contract-v2 hash record."""

    transaction_id: str
    metadata_hash: str
    weights_hash: str
    canonical_metadata_json: str
    recorded_at_utc: str
    backend: str


@dataclass(frozen=True)
class VerificationOutcome:
    """Structured result of verifying a single incoming client submission."""

    accepted: bool
    status_code: str
    rejection_layer: str
    reason: str
    ledger_tx_id: str | None = None
    triggered_rules: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["triggered_rules"] = list(self.triggered_rules)
        return d


@dataclass(frozen=True)
class UpdateAuditEvent:
    """Single JSONL audit event recorded for each client submission."""

    model_label: str
    scenario_id: str
    defense_mode: str
    ledger_backend: str
    round_id: int
    client_id: str
    update_id: str
    submission_role: str
    accepted: bool
    status_code: str
    rejection_layer: str
    reason: str
    ledger_tx_id: str | None
    triggered_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["triggered_rules"] = list(self.triggered_rules)
        return d


@dataclass(frozen=True)
class EvalSnapshot:
    """IDS evaluation snapshot on the locked Test set (before or after FL aggregation)."""

    accuracy: float
    macro_f1: float
    benign_fpr: float | None
    per_class_fnr: dict[str, float | None]
    global_model_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoundScenarioResult:
    """Complete before/after metrics and security outcome for one FL round scenario."""

    model_label: str
    model_id: str
    model_version: str
    scenario_id: str
    scenario_group: str
    defense_mode: str
    ledger_backend: str
    round_id: int
    round_status: str
    total_submissions: int
    accepted_clients: int
    rejected_submissions: int
    quarantined_submissions: int
    total_samples_aggregated: int
    reject_codes: tuple[str, ...]
    global_hash_changed: bool
    before: EvalSnapshot
    after: EvalSnapshot
    delta_accuracy: float
    delta_macro_f1: float
    delta_benign_fpr: float | None
    delta_per_class_fnr: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reject_codes"] = list(self.reject_codes)
        return d


class MarkedContractV2Ledger:
    """Explicitly marked contract-v2 in-memory hash ledger matching PR #76 semantics.

    Used when `blockchain.simulator.PermissionedHashLedger` is not yet merged onto `main`.
    Enforces writer/reader/participant allowlists, idempotent retries on exact canonical
    metadata, and strict rejection of `DUPLICATE_UPDATE_CONFLICT`, `NONCE_REUSE`, and
    `DUPLICATE_CLIENT_UPDATE`.
    """

    backend_name: str = "marked_local_mock_v2"

    @staticmethod
    def _validated_id_set(values: Collection[str], label: str) -> frozenset[str]:
        if isinstance(values, (str, bytes)):
            raise TypeError(f"{label.upper()}_ALLOWLIST_MUST_BE_A_COLLECTION")
        normalized = frozenset(values)
        if not normalized or any(not isinstance(v, str) or not v.strip() for v in normalized):
            raise ValueError(f"INVALID_{label.upper()}_ALLOWLIST")
        return normalized

    def __init__(
        self,
        *,
        authorized_writers: Collection[str],
        authorized_participants: Mapping[str, Collection[str]],
        authorized_readers: Collection[str],
    ) -> None:
        self._writers = self._validated_id_set(authorized_writers, "writer")
        self._readers = self._validated_id_set(authorized_readers, "reader")
        if not isinstance(authorized_participants, Mapping) or not authorized_participants:
            raise ValueError("INVALID_TASK_ALLOWLIST")
        self._participants: dict[str, frozenset[str]] = {}
        for task_id, participants in authorized_participants.items():
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError("INVALID_TASK_ALLOWLIST")
            self._participants[task_id] = self._validated_id_set(participants, "participant")
        self._records: dict[tuple[str, str], LedgerRecordView] = {}
        self._nonces: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._round_updates: dict[tuple[str, int, str], tuple[str, str]] = {}

    @property
    def record_count(self) -> int:
        return len(self._records)

    def write_hash(self, caller_id: str, metadata: Mapping[str, Any]) -> LedgerRecordView:
        if caller_id not in self._writers:
            raise PermissionError("WRITER_NOT_AUTHORIZED")
        if not isinstance(metadata, Mapping):
            raise TypeError("METADATA_MUST_BE_A_MAPPING")
        allowed_fields = frozenset(REQUIRED_FIELDS) | frozenset(OPTIONAL_FIELDS) | EXCLUDED_LEDGER_FIELDS
        unsupported = set(metadata.keys()) - allowed_fields
        if unsupported:
            raise ValueError(f"UNSUPPORTED_METADATA_FIELDS:{','.join(sorted(map(str, unsupported)))}")
        status, reason = validate_metadata(metadata)
        if status != VALID:
            raise ValueError(f"CONTRACT_VALIDATION_FAILED:{status}:{reason}")

        task_id = str(metadata["task_id"])
        participant_id = str(metadata["participant_id"])
        if participant_id not in self._participants.get(task_id, frozenset()):
            raise PermissionError("PARTICIPANT_NOT_AUTHORIZED")

        ts = str(metadata["timestamp"])
        parsed = datetime.fromisoformat(ts[:-1] + "+00:00" if ts.endswith("Z") else ts)
        if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
            raise ValueError("TIMESTAMP_MUST_BE_UTC")

        canonical_bytes = canonical_metadata_bytes(metadata)
        canonical_json = canonical_bytes.decode("utf-8")
        digest = hashlib.sha256(canonical_bytes).hexdigest()

        identity = (task_id, str(metadata["update_id"]))
        existing = self._records.get(identity)
        if existing is not None:
            if existing.canonical_metadata_json == canonical_json:
                return existing
            raise ValueError("DUPLICATE_UPDATE_CONFLICT")

        nonce_key = (task_id, participant_id, str(metadata["nonce"]))
        if nonce_key in self._nonces:
            raise ValueError("NONCE_REUSE")

        round_key = (task_id, int(metadata["round_id"]), participant_id)
        if round_key in self._round_updates:
            raise ValueError("DUPLICATE_CLIENT_UPDATE")

        tx_id = f"simtx-{len(self._records) + 1:08d}"
        rec = LedgerRecordView(
            transaction_id=tx_id,
            metadata_hash=digest,
            weights_hash=str(metadata["weights_hash"]),
            canonical_metadata_json=canonical_json,
            recorded_at_utc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            backend=self.backend_name,
        )
        self._records[identity] = rec
        self._nonces[nonce_key] = identity
        self._round_updates[round_key] = identity
        return rec

    def read_hash(self, caller_id: str, *, task_id: str, update_id: str) -> LedgerRecordView | None:
        if caller_id not in self._readers:
            raise PermissionError("READER_NOT_AUTHORIZED")
        return self._records.get((task_id, update_id))


def create_ledger(
    *,
    authorized_writers: Collection[str],
    authorized_participants: Mapping[str, Collection[str]],
    authorized_readers: Collection[str],
) -> tuple[Any, str]:
    """Use PR #76 `PermissionedHashLedger` when present, else marked local contract-v2 mock."""
    try:
        from blockchain.simulator import PermissionedHashLedger

        ledger = PermissionedHashLedger(
            authorized_writers=authorized_writers,
            authorized_participants=authorized_participants,
            authorized_readers=authorized_readers,
        )
        return ledger, "blockchain_simulator_v1"
    except ImportError:
        ledger = MarkedContractV2Ledger(
            authorized_writers=authorized_writers,
            authorized_participants=authorized_participants,
            authorized_readers=authorized_readers,
        )
        return ledger, ledger.backend_name


def _extract_record_fields(record: Any) -> tuple[str, str, str]:
    tx_id = str(getattr(record, "transaction_id", ""))
    meta_hash = str(getattr(record, "metadata_hash", ""))
    weights_hash = getattr(record, "weights_hash", None)
    if weights_hash is None:
        meta_obj = getattr(record, "metadata", {}) or {}
        weights_hash = meta_obj.get("weights_hash", "")
    return tx_id, meta_hash, str(weights_hash)


def build_contract_v2_metadata(
    update: ClientUpdatePackage,
    *,
    weights_hash_override: str | None = None,
    round_id_override: int | None = None,
    model_version_override: str | None = None,
    num_samples_override: int | None = None,
) -> dict[str, Any]:
    """Build contract-v2 metadata aligned with `src/w08_b1/hash_metadata.py` and PR #76."""
    return build_metadata(
        task_id=update.task_id,
        model_id=update.model_id,
        model_version=model_version_override if model_version_override is not None else update.model_version,
        round_id=round_id_override if round_id_override is not None else update.round_id,
        update_id=update.update_id,
        participant_id=update.client_id,
        weights_hash=weights_hash_override if weights_hash_override is not None else update.weights_sha256,
        serialization_version=SERIALIZATION_VERSION,
        num_samples=num_samples_override if num_samples_override is not None else update.num_samples,
        nonce=update.nonce,
        timestamp=update.submitted_at_utc,
    )


@torch.no_grad()
def _forward_batched(model: torch.nn.Module, x_tensor: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch_size, shuffle=False)
    chunks: list[torch.Tensor] = []
    for (xb,) in loader:
        chunks.append(model(xb).detach().cpu())
    return torch.cat(chunks, dim=0)


def evaluate_model_snapshot(
    model: torch.nn.Module,
    x_eval: torch.Tensor,
    y_eval: np.ndarray,
    *,
    temperature: float = 1.0,
    class_order: Sequence[str] = CLASS_ORDER_MULTICLASS,
) -> tuple[EvalSnapshot, torch.Tensor]:
    """Compute IDS metrics and canonical state_dict SHA-256 on a detached model copy."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError(f"INVALID_TEMPERATURE: expected positive finite float, got {temperature!r}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"INVALID_TEMPERATURE: {temperature!r}")
    y_arr = np.asarray(y_eval)
    if y_arr.ndim != 1 or len(y_arr) == 0 or int(x_eval.shape[0]) != len(y_arr):
        raise ValueError(
            f"EMPTY_OR_MISMATCHED_EVAL_SPLIT: x_eval={tuple(x_eval.shape)}, y_eval={tuple(y_arr.shape)}"
        )
    if y_arr.dtype == np.bool_ or not np.issubdtype(y_arr.dtype, np.integer):
        raise ValueError(f"INVALID_EVAL_LABELS_DTYPE: {y_arr.dtype}")

    state = {k: v.detach().cpu().to(dtype=torch.float32).contiguous() for k, v in model.state_dict().items()}
    state_finite = all(bool(torch.isfinite(t).all()) for t in state.values())
    model_hash = compute_state_dict_sha256(state) if state_finite else "NON_FINITE_GLOBAL_STATE"

    logits = _forward_batched(model, x_eval)
    raw_logits = logits.to(dtype=torch.float64)
    raw_finite = bool(torch.isfinite(raw_logits).all())
    scaled = raw_logits / float(temperature)
    scaled_finite = bool(torch.isfinite(scaled).all())
    if raw_finite and not scaled_finite:
        raise ValueError(
            f"TEMPERATURE_SCALING_OVERFLOW: dividing finite logits by temperature={temperature!r} produced Inf/NaN."
        )
    if not raw_finite:
        snap = EvalSnapshot(
            accuracy=0.0,
            macro_f1=0.0,
            benign_fpr=1.0 if int(np.sum(y_arr == 0)) > 0 else None,
            per_class_fnr={
                cname: (1.0 if int(np.sum(y_arr == idx)) > 0 else None)
                for idx, cname in enumerate(class_order)
            },
            global_model_hash=model_hash,
        )
        return snap, logits

    preds = torch.softmax(scaled, dim=-1).numpy().argmax(axis=1).astype(np.int64)
    cm = confusion_matrix(y_arr, preds, labels=list(range(len(class_order))))
    acc = float(accuracy_score(y_arr, preds))
    mf1 = float(f1_score(y_arr, preds, average="macro", zero_division=0))
    normal_total = int(cm[0].sum())
    fpr: float | None = float((normal_total - cm[0, 0]) / normal_total) if normal_total > 0 else None
    fnr: dict[str, float | None] = {}
    for idx, cname in enumerate(class_order):
        sup = int(cm[idx].sum())
        fnr[cname] = float(1.0 - (cm[idx, idx] / sup)) if sup > 0 else None
    return EvalSnapshot(
        accuracy=acc,
        macro_f1=mf1,
        benign_fpr=fpr,
        per_class_fnr=fnr,
        global_model_hash=model_hash,
    ), logits


def _clone_cpu_float32_state(state_dict: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (k, v.detach().cpu().to(dtype=torch.float32).clone().contiguous())
        for k, v in state_dict.items()
    )


def _reorder_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    expected_keys: Sequence[str],
) -> OrderedDict[str, torch.Tensor]:
    if set(state_dict.keys()) != set(expected_keys) or len(state_dict) != len(expected_keys):
        raise ValueError("STATE_DICT_KEYS_MISMATCH")
    return OrderedDict((k, state_dict[k].detach().cpu().contiguous()) for k in expected_keys)


def _ensure_validator_compat_model(model: torch.nn.Module) -> torch.nn.Module:
    """Ensure a detached model copy exposes `export_cpu_state_dict()` expected by C2 UpdateValidator."""
    copy_model = deepcopy(model)
    if not hasattr(copy_model, "export_cpu_state_dict"):
        if hasattr(copy_model, "export_canonical_state_dict"):
            copy_model.export_cpu_state_dict = copy_model.export_canonical_state_dict  # type: ignore[attr-defined]
        else:
            copy_model.export_cpu_state_dict = lambda: _clone_cpu_float32_state(copy_model.state_dict())  # type: ignore[attr-defined]
    return copy_model


class FLIntegrityGate:
    """Server-side pre-aggregation verification gate supporting 3 explicit defense modes."""

    def __init__(
        self,
        *,
        task_id: str,
        round_id: int,
        reference_model: torch.nn.Module,
        defense_mode: str,
        ledger: Any,
        reader_id: str,
        probe_x: torch.Tensor | None = None,
        probe_y: np.ndarray | None = None,
        probe_ref_logits: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> None:
        if defense_mode not in DEFENSE_MODES:
            raise ValueError(f"INVALID_DEFENSE_MODE: {defense_mode!r}")
        self.task_id = task_id
        self.round_id = round_id
        self.defense_mode = defense_mode
        self.ledger = ledger
        self.reader_id = reader_id
        self.reference_model = _ensure_validator_compat_model(reference_model)
        self.reference_state = _clone_cpu_float32_state(self.reference_model.state_dict())
        self.expected_keys = list(self.reference_state.keys())
        self.validator = UpdateValidator(
            task_id=task_id,
            model=self.reference_model,
            round_id=round_id,
        )
        self.probe_x = probe_x
        self.probe_y = probe_y
        self.probe_ref_logits = probe_ref_logits
        self.temperature = temperature
        self._seen_nonces: set[tuple[str, str]] = set()

    def verify_submission(
        self,
        *,
        update: ClientUpdatePackage,
        payload_bytes: bytes,
        metadata: Mapping[str, Any],
    ) -> tuple[VerificationOutcome, ClientUpdatePackage | None]:
        """Verify incoming serialized payload + metadata + package before FedAvg."""
        if self.defense_mode == "no_verify":
            try:
                decoded = deserialize_weights(payload_bytes)
                ordered = _reorder_state_dict(decoded, self.expected_keys)
            except (SerializationError, ValueError, TypeError, KeyError, RuntimeError, struct.error, OSError) as exc:
                return VerificationOutcome(
                    accepted=False,
                    status_code="PAYLOAD_CORRUPTED",
                    rejection_layer="transport",
                    reason=f"PAYLOAD_CORRUPTED:{type(exc).__name__}",
                ), None
            pkg = ClientUpdatePackage(
                task_id=update.task_id,
                round_id=update.round_id,
                client_id=update.client_id,
                update_id=update.update_id,
                model_id=update.model_id,
                model_version=update.model_version,
                model_signature=update.model_signature,
                updated_state_dict=ordered,
                num_samples=update.num_samples,
                weights_sha256=update.weights_sha256,
                nonce=update.nonce,
                submitted_at_utc=update.submitted_at_utc,
            )
            return VerificationOutcome(
                accepted=True,
                status_code="ACCEPTED_NO_VERIFY",
                rejection_layer="none",
                reason="BYPASSED_BY_NO_VERIFY_MODE",
            ), pkg

        # --- Layer 1: Payload deserialization + contract-v2 metadata + ledger + C2 validator ---
        try:
            decoded = deserialize_weights(payload_bytes)
            ordered = _reorder_state_dict(decoded, self.expected_keys)
        except (SerializationError, ValueError, TypeError, KeyError, RuntimeError, struct.error, OSError) as exc:
            return VerificationOutcome(
                accepted=False,
                status_code="PAYLOAD_CORRUPTED",
                rejection_layer="layer1_transport",
                reason=f"PAYLOAD_CORRUPTED:{type(exc).__name__}",
                triggered_rules=("L1_PAYLOAD_CORRUPTED",),
            ), None

        for key, tensor in ordered.items():
            if not bool(torch.isfinite(tensor).all()):
                return VerificationOutcome(
                    accepted=False,
                    status_code="NON_FINITE_TENSOR",
                    rejection_layer="layer1_validator",
                    reason=f"NON_FINITE_TENSOR:{key}",
                    triggered_rules=("L1_NON_FINITE_TENSOR",),
                ), None

        if not isinstance(metadata, Mapping):
            return VerificationOutcome(
                accepted=False,
                status_code="INVALID_METADATA",
                rejection_layer="layer1_metadata",
                reason="METADATA_MUST_BE_A_MAPPING",
                triggered_rules=("L1_METADATA_INVALID",),
            ), None

        allowed_fields = frozenset(REQUIRED_FIELDS) | frozenset(OPTIONAL_FIELDS) | EXCLUDED_LEDGER_FIELDS
        unsupported = set(metadata.keys()) - allowed_fields
        if unsupported:
            return VerificationOutcome(
                accepted=False,
                status_code="INVALID_METADATA",
                rejection_layer="layer1_metadata",
                reason=f"UNSUPPORTED_METADATA_FIELDS:{','.join(sorted(map(str, unsupported)))}",
                triggered_rules=("L1_METADATA_INVALID",),
            ), None

        meta_status, meta_reason = validate_metadata(metadata)
        if meta_status != VALID:
            return VerificationOutcome(
                accepted=False,
                status_code=meta_status,
                rejection_layer="layer1_metadata",
                reason=f"METADATA_INVALID:{meta_reason}",
                triggered_rules=("L1_METADATA_INVALID",),
            ), None

        cand_meta_hash = compute_metadata_hash(metadata)
        if "metadata_hash" in metadata and metadata["metadata_hash"] != cand_meta_hash:
            return VerificationOutcome(
                accepted=False,
                status_code="METADATA_MISMATCH",
                rejection_layer="layer1_metadata",
                reason="DECLARED_METADATA_HASH_MISMATCH",
                triggered_rules=("L1_METADATA_HASH_MISMATCH",),
            ), None

        if int(metadata["round_id"]) != self.round_id:
            return VerificationOutcome(
                accepted=False,
                status_code="ROUND_ID_MISMATCH",
                rejection_layer="layer1_metadata",
                reason="ROUND_ID_MISMATCH",
                triggered_rules=("L1_ROUND_MISMATCH",),
            ), None

        if (str(metadata["model_id"]), str(metadata["model_version"])) != (
            self.validator.model_id,
            self.validator.model_version,
        ):
            return VerificationOutcome(
                accepted=False,
                status_code="MODEL_VERSION_MISMATCH",
                rejection_layer="layer1_metadata",
                reason="MODEL_VERSION_MISMATCH",
                triggered_rules=("L1_MODEL_VERSION_MISMATCH",),
            ), None

        nonce_pair = (str(metadata["participant_id"]), str(metadata["nonce"]))
        if nonce_pair in self._seen_nonces:
            return VerificationOutcome(
                accepted=False,
                status_code="NONCE_REUSE",
                rejection_layer="layer1_replay",
                reason="NONCE_REUSE",
                triggered_rules=("L1_NONCE_REUSE",),
            ), None

        record = self.ledger.read_hash(
            self.reader_id,
            task_id=str(metadata["task_id"]),
            update_id=str(metadata["update_id"]),
        )
        if record is None:
            return VerificationOutcome(
                accepted=False,
                status_code="NOT_FOUND",
                rejection_layer="layer1_ledger",
                reason="LEDGER_RECORD_NOT_FOUND",
                triggered_rules=("L1_LEDGER_NOT_FOUND",),
            ), None

        tx_id, rec_meta_hash, rec_weights_hash = _extract_record_fields(record)
        if cand_meta_hash != rec_meta_hash:
            return VerificationOutcome(
                accepted=False,
                status_code="METADATA_MISMATCH",
                rejection_layer="layer1_ledger",
                reason="METADATA_HASH_MISMATCH_WITH_LEDGER",
                ledger_tx_id=tx_id,
                triggered_rules=("L1_METADATA_HASH_MISMATCH",),
            ), None

        # P1-01: strictly bind incoming ClientUpdatePackage fields to ledger-verified metadata.
        binding_checks = (
            ("task_id", update.task_id == str(metadata["task_id"]) and str(metadata["task_id"]) == self.task_id),
            ("round_id", not isinstance(update.round_id, bool) and update.round_id == int(metadata["round_id"])),
            ("model_id", update.model_id == str(metadata["model_id"])),
            ("model_version", update.model_version == str(metadata["model_version"])),
            ("update_id", update.update_id == str(metadata["update_id"])),
            ("participant_id", update.client_id == str(metadata["participant_id"])),
            (
                "num_samples",
                not isinstance(update.num_samples, bool) and update.num_samples == int(metadata["num_samples"]),
            ),
            ("nonce", update.nonce == str(metadata["nonce"])),
            ("timestamp", update.submitted_at_utc == str(metadata["timestamp"])),
        )
        for field_name, matched in binding_checks:
            if not matched:
                return VerificationOutcome(
                    accepted=False,
                    status_code="METADATA_MISMATCH",
                    rejection_layer="layer1_metadata",
                    reason=f"PACKAGE_METADATA_BINDING_MISMATCH:{field_name}",
                    ledger_tx_id=tx_id,
                    triggered_rules=("L1_PACKAGE_METADATA_MISMATCH",),
                ), None

        recomputed_weights_hash = compute_state_dict_sha256(ordered)
        if recomputed_weights_hash != str(metadata["weights_hash"]) or recomputed_weights_hash != rec_weights_hash:
            return VerificationOutcome(
                accepted=False,
                status_code="WEIGHTS_HASH_MISMATCH",
                rejection_layer="layer1_ledger",
                reason="WEIGHTS_HASH_MISMATCH",
                ledger_tx_id=tx_id,
                triggered_rules=("L1_WEIGHTS_SHA256_MISMATCH",),
            ), None

        pkg = ClientUpdatePackage(
            task_id=update.task_id,
            round_id=update.round_id,
            client_id=update.client_id,
            update_id=update.update_id,
            model_id=update.model_id,
            model_version=update.model_version,
            model_signature=update.model_signature,
            updated_state_dict=ordered,
            num_samples=update.num_samples,
            weights_sha256=update.weights_sha256,
            nonce=update.nonce,
            submitted_at_utc=update.submitted_at_utc,
        )
        try:
            self.validator.validate(pkg)
        except UpdateValidationError as exc:
            return VerificationOutcome(
                accepted=False,
                status_code=str(exc),
                rejection_layer="layer1_validator",
                reason=str(exc),
                ledger_tx_id=tx_id,
                triggered_rules=(f"L1_{exc}",),
            ), None

        # --- Layer 2 + Layer 3 (W08-A2 weight & output poisoning probe) ---
        if self.defense_mode == "three_layer_gate":
            if self.probe_x is None or self.probe_y is None or self.probe_ref_logits is None:
                raise ValueError("THREE_LAYER_GATE_REQUIRES_PROBE_DATA")
            w_metrics = compare_state_dicts(self.reference_state, ordered)
            probe_model = deepcopy(self.reference_model)
            probe_model.load_state_dict(ordered, strict=True)
            cand_logits = _forward_batched(probe_model, self.probe_x)
            o_metrics = compare_model_outputs(
                self.probe_ref_logits,
                cand_logits,
                self.probe_y,
                class_order=CLASS_ORDER_MULTICLASS,
                temperature=self.temperature,
            )
            # Hash & ledger already verified at Layer 1; evaluate L2/L3 for valid-hash poisoning.
            decision = evaluate_three_layer_decision(
                w_metrics,
                o_metrics,
                sender_recomputed_valid_hash=True,
            )
            if decision.recommended_action == "QUARANTINE_SUSPECTED_POISONING":
                return VerificationOutcome(
                    accepted=False,
                    status_code="QUARANTINE_SUSPECTED_POISONING",
                    rejection_layer="layer2_3_probe",
                    reason="QUARANTINE_SUSPECTED_POISONING",
                    ledger_tx_id=tx_id,
                    triggered_rules=decision.triggered_rules,
                ), None

        self.validator.mark_accepted(pkg)
        self._seen_nonces.add(nonce_pair)
        return VerificationOutcome(
            accepted=True,
            status_code="VALID",
            rejection_layer="none",
            reason="ACCEPTED",
            ledger_tx_id=tx_id,
        ), pkg


def build_honest_client_updates(
    base_model: torch.nn.Module,
    x_train: torch.Tensor,
    y_train: np.ndarray,
    *,
    num_clients: int = 3,
    samples_per_client: int = 512,
    lr: float = 1e-4,
    batch_size: int = 64,
    seed: int = 42,
) -> list[tuple[str, OrderedDict[str, torch.Tensor], int]]:
    """Train deterministic disjoint real-data local client updates from a frozen base model."""
    if isinstance(num_clients, bool) or not isinstance(num_clients, int):
        raise TypeError(f"INVALID_NUM_CLIENTS: expected int >= 2, got {num_clients!r}")
    if num_clients < 2:
        raise ValueError("num_clients must be >= 2")
    if isinstance(samples_per_client, bool) or not isinstance(samples_per_client, int):
        raise TypeError(f"INVALID_SAMPLES_PER_CLIENT: expected positive int, got {samples_per_client!r}")
    if samples_per_client <= 0:
        raise ValueError(f"INVALID_SAMPLES_PER_CLIENT: expected positive int, got {samples_per_client!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError(f"INVALID_BATCH_SIZE: expected positive int, got {batch_size!r}")
    if batch_size <= 0:
        raise ValueError(f"INVALID_BATCH_SIZE: expected positive int, got {batch_size!r}")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise TypeError(f"INVALID_LR: expected positive finite float, got {lr!r}")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"INVALID_LR: expected positive finite float, got {lr!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"INVALID_SEED: expected int, got {seed!r}")

    n_total = len(y_train)
    if n_total < num_clients or int(x_train.shape[0]) != n_total:
        raise ValueError("Not enough training samples to split across clients")

    rng = np.random.default_rng(seed)
    # Stratified deterministic disjoint slice per client so every honest update is stable
    indices_by_client: list[list[int]] = [[] for _ in range(num_clients)]
    per_client_cap = min(samples_per_client, n_total // num_clients)
    perm = rng.permutation(n_total)
    for c_idx in range(num_clients):
        start = c_idx * per_client_cap
        indices_by_client[c_idx] = perm[start : start + per_client_cap].tolist()

    updates: list[tuple[str, OrderedDict[str, torch.Tensor], int]] = []
    criterion = torch.nn.CrossEntropyLoss()
    for c_idx, idxs in enumerate(indices_by_client):
        torch.manual_seed(seed + c_idx + 1)
        local_model = deepcopy(base_model)
        local_model.train()
        optimizer = torch.optim.Adam(local_model.parameters(), lr=lr)
        x_sub = x_train[idxs]
        y_sub = torch.from_numpy(np.asarray(y_train[idxs], dtype=np.int64))
        loader = DataLoader(TensorDataset(x_sub, y_sub), batch_size=batch_size, shuffle=False)
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(local_model(xb), yb)
            loss.backward()
            optimizer.step()
        local_model.eval()
        sd = _clone_cpu_float32_state(local_model.state_dict())
        updates.append((f"client_{c_idx}", sd, len(idxs)))
    return updates


def _make_package(
    *,
    task_id: str,
    round_id: int,
    client_id: str,
    update_id: str,
    nonce: str,
    model: torch.nn.Module,
    state_dict: OrderedDict[str, torch.Tensor],
    num_samples: int,
    submitted_at_utc: str = "2026-12-28T03:00:00Z",
    model_version_override: str | None = None,
) -> ClientUpdatePackage:
    return ClientUpdatePackage(
        task_id=task_id,
        round_id=round_id,
        client_id=client_id,
        update_id=update_id,
        model_id=model.model_id,
        model_version=model_version_override if model_version_override is not None else model.model_version,
        model_signature=model.compute_model_signature(),
        updated_state_dict=state_dict,
        num_samples=num_samples,
        weights_sha256=compute_state_dict_sha256(state_dict),
        nonce=nonce,
        submitted_at_utc=submitted_at_utc,
    )


def _poison_classifier_head(
    state_dict: Mapping[str, torch.Tensor],
    scale: float = -8.0,
) -> OrderedDict[str, torch.Tensor]:
    cand = _clone_cpu_float32_state(state_dict)
    target_keys = [k for k in cand if k.startswith("classifier.")]
    if not target_keys:
        target_keys = [next(reversed(cand.keys()))]
    for k in target_keys:
        cand[k] = scale * cand[k]
    return cand


def _poison_sign_flip(
    state_dict: Mapping[str, torch.Tensor],
    scale: float = -3.0,
) -> OrderedDict[str, torch.Tensor]:
    cand = _clone_cpu_float32_state(state_dict)
    for k in cand:
        cand[k] = scale * cand[k]
    return cand


def run_fl_integrity_scenario(
    *,
    model_label: str,
    base_model: torch.nn.Module,
    honest_updates: Sequence[tuple[str, OrderedDict[str, torch.Tensor], int]],
    x_eval: torch.Tensor,
    y_eval: np.ndarray,
    before_snapshot: EvalSnapshot,
    before_logits: torch.Tensor,
    scenario_id: str,
    scenario_group: str,
    defense_mode: str,
    probe_x: torch.Tensor | None = None,
    probe_y: np.ndarray | None = None,
    probe_ref_logits: torch.Tensor | None = None,
    probe_slice_size: int = 2000,
    temperature: float = 1.0,
    min_fit_clients: int = 2,
) -> tuple[RoundScenarioResult, list[UpdateAuditEvent]]:
    """Run one deterministic FL round comparing intact vs tampered client submissions."""
    if len(honest_updates) < 3:
        raise ValueError("At least 3 honest client updates are required.")

    task_id = f"SGOD-P3-W09-A2-{model_label}-{scenario_id}"
    round_id = 2
    writer_id = "fl_client_gateway"
    reader_id = "fl_server_verifier"
    honest_ids = [cid for cid, _, _ in honest_updates]

    ledger, backend_name = create_ledger(
        authorized_writers=[writer_id],
        authorized_participants={task_id: honest_ids},
        authorized_readers=[reader_id],
    )

    if defense_mode == "three_layer_gate":
        if probe_x is None or probe_y is None or probe_ref_logits is None:
            raise ValueError(
                "THREE_LAYER_GATE_REQUIRES_PROBE_DATA: explicit probe_x, probe_y, and "
                "probe_ref_logits must be provided (fallback to evaluation split is forbidden)."
            )
        probe_n = min(probe_slice_size, len(probe_y))
        eff_probe_x: torch.Tensor | None = probe_x[:probe_n]
        eff_probe_y: np.ndarray | None = probe_y[:probe_n]
        eff_probe_ref_logits: torch.Tensor | None = probe_ref_logits[:probe_n]
    else:
        eff_probe_x = None
        eff_probe_y = None
        eff_probe_ref_logits = None

    gate = FLIntegrityGate(
        task_id=task_id,
        round_id=round_id,
        reference_model=base_model,
        defense_mode=defense_mode,
        ledger=ledger,
        reader_id=reader_id,
        probe_x=eff_probe_x,
        probe_y=eff_probe_y,
        probe_ref_logits=eff_probe_ref_logits,
        temperature=temperature,
    )

    # Prepare submissions: (submission_role, pkg, payload_bytes, metadata, record_on_ledger)
    submissions: list[tuple[str, ClientUpdatePackage, bytes, dict[str, Any], bool]] = []

    # Clients 0 and 1 are always honest baseline participants.
    honest_pkgs: list[ClientUpdatePackage] = []
    honest_metas: list[dict[str, Any]] = []
    honest_payloads: list[bytes] = []
    for idx in (0, 1):
        cid, sd, n_k = honest_updates[idx]
        pkg = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid,
            update_id=f"{scenario_id}-r1-{cid}",
            nonce=f"nonce-{scenario_id}-r1-{cid}",
            model=base_model,
            state_dict=_clone_cpu_float32_state(sd),
            num_samples=n_k,
            submitted_at_utc=f"2026-12-28T03:00:0{idx}Z",
        )
        meta = build_contract_v2_metadata(pkg)
        payload = serialize_weights(pkg.updated_state_dict)
        ledger.write_hash(writer_id, meta)
        honest_pkgs.append(pkg)
        honest_metas.append(meta)
        honest_payloads.append(payload)
        submissions.append(("honest_client", pkg, payload, meta, True))

    cid2, sd2_orig, n2 = honest_updates[2]
    sd2 = _clone_cpu_float32_state(sd2_orig)
    target_key = "classifier.weight" if "classifier.weight" in sd2 else next(reversed(sd2.keys()))

    if scenario_id in ("intact_all_honest_l1", "intact_all_honest_l123"):
        pkg2 = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2 = build_contract_v2_metadata(pkg2)
        ledger.write_hash(writer_id, meta2)
        submissions.append(("honest_client", pkg2, serialize_weights(sd2), meta2, True))

    elif scenario_id in ("transit_bit_flip_lsb_no_verify", "transit_bit_flip_lsb_verified"):
        pkg2_clean = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2 = build_contract_v2_metadata(pkg2_clean)
        ledger.write_hash(writer_id, meta2)
        tampered_sd = _clone_cpu_float32_state(sd2)
        tampered_sd[target_key] = _flip_single_float32_bit(tampered_sd[target_key], bit_pos=0)
        submissions.append(("tampered_transit_lsb", pkg2_clean, serialize_weights(tampered_sd), meta2, True))

    elif scenario_id in ("transit_bit_flip_exp_no_verify", "transit_bit_flip_exp_verified"):
        pkg2_clean = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2 = build_contract_v2_metadata(pkg2_clean)
        ledger.write_hash(writer_id, meta2)
        tampered_sd = _clone_cpu_float32_state(sd2)
        # Flip bit 30 (MSB exponent bit -> severe magnitude corruption in transit while finite)
        tampered_sd[target_key] = _flip_single_float32_bit(tampered_sd[target_key], bit_pos=30)
        submissions.append(("tampered_transit_exp", pkg2_clean, serialize_weights(tampered_sd), meta2, True))

    elif scenario_id == "transit_corrupt_payload_verified":
        pkg2_clean = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2 = build_contract_v2_metadata(pkg2_clean)
        ledger.write_hash(writer_id, meta2)
        corrupted_bytes = serialize_weights(sd2)[:32]
        submissions.append(("tampered_corrupt_payload", pkg2_clean, corrupted_bytes, meta2, True))

    elif scenario_id == "transit_nan_weights_verified":
        pkg2_clean = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2 = build_contract_v2_metadata(pkg2_clean)
        ledger.write_hash(writer_id, meta2)
        nan_sd = _clone_cpu_float32_state(sd2)
        nan_sd[target_key].reshape(-1)[0] = float("nan")
        submissions.append(("tampered_nan_weights", pkg2_clean, serialize_weights(nan_sd), meta2, True))

    elif scenario_id == "replay_duplicate_and_nonce_verified":
        # Matrix exercises NONCE_REUSE, NOT_FOUND (unrecorded second update), and ROUND_ID_MISMATCH;
        # ledger & validator DUPLICATE_CLIENT_UPDATE enforcement is verified in dedicated unit tests.
        submissions.append(("replay_same_round_exact", honest_pkgs[0], honest_payloads[0], honest_metas[0], True))
        pkg_dup_c0 = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=honest_pkgs[0].client_id,
            update_id=f"{scenario_id}-r1-dup-c0",
            nonce=f"nonce-{scenario_id}-r1-dup-c0",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:03Z",
        )
        meta_dup_c0 = build_contract_v2_metadata(pkg_dup_c0)
        submissions.append(("replay_second_update_same_client", pkg_dup_c0, serialize_weights(sd2), meta_dup_c0, False))
        # Stale round_id replay from round 1 while active round is 2
        pkg_stale = _make_package(
            task_id=task_id,
            round_id=1,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-stale-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-stale-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:04Z",
        )
        meta_stale = build_contract_v2_metadata(pkg_stale)
        ledger.write_hash(writer_id, meta_stale)
        submissions.append(("replay_stale_round_id", pkg_stale, serialize_weights(sd2), meta_stale, True))

    elif scenario_id == "metadata_and_auth_tamper_verified":
        # Matrix exercises METADATA_MISMATCH, MODEL_VERSION_MISMATCH, and NOT_FOUND;
        # WRITER_NOT_AUTHORIZED / PARTICIPANT_NOT_AUTHORIZED / READER_NOT_AUTHORIZED are verified in unit tests.
        pkg2 = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2_recorded = build_contract_v2_metadata(pkg2)
        ledger.write_hash(writer_id, meta2_recorded)
        meta2_spoofed_nk = build_contract_v2_metadata(pkg2, num_samples_override=999_999)
        submissions.append(("tampered_metadata_num_samples", pkg2, serialize_weights(sd2), meta2_spoofed_nk, True))

        # 2. Wrong model_version -> MODEL_VERSION_MISMATCH
        pkg_bad_ver = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-badver",
            nonce=f"nonce-{scenario_id}-r1-badver",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:03Z",
            model_version_override="9.9.9",
        )
        meta_bad_ver = build_contract_v2_metadata(pkg_bad_ver)
        submissions.append(("tampered_model_version", pkg_bad_ver, serialize_weights(sd2), meta_bad_ver, False))

        # 3. Unrecorded update (never written to ledger) -> NOT_FOUND
        pkg_unrec = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-unrecorded",
            nonce=f"nonce-{scenario_id}-r1-unrecorded",
            model=base_model,
            state_dict=sd2,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:04Z",
        )
        meta_unrec = build_contract_v2_metadata(pkg_unrec)
        submissions.append(("unrecorded_ledger_update", pkg_unrec, serialize_weights(sd2), meta_unrec, False))

    elif scenario_id in ("poison_sign_flip_valid_hash_l1_only", "poison_sign_flip_valid_hash_l123"):
        poisoned_sd = _poison_sign_flip(sd2, scale=-3.0)
        pkg2_poison = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=poisoned_sd,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2_poison = build_contract_v2_metadata(pkg2_poison)
        # Compromised authorized client legitimately records its poisoned hash on ledger!
        ledger.write_hash(writer_id, meta2_poison)
        submissions.append(("poisoned_sign_flip_valid_hash", pkg2_poison, serialize_weights(poisoned_sd), meta2_poison, True))

    elif scenario_id in ("poison_head_valid_hash_l1_only", "poison_head_valid_hash_l123"):
        poisoned_sd = _poison_classifier_head(sd2, scale=-8.0)
        pkg2_poison = _make_package(
            task_id=task_id,
            round_id=round_id,
            client_id=cid2,
            update_id=f"{scenario_id}-r1-{cid2}",
            nonce=f"nonce-{scenario_id}-r1-{cid2}",
            model=base_model,
            state_dict=poisoned_sd,
            num_samples=n2,
            submitted_at_utc="2026-12-28T03:00:02Z",
        )
        meta2_poison = build_contract_v2_metadata(pkg2_poison)
        ledger.write_hash(writer_id, meta2_poison)
        submissions.append(("poisoned_head_valid_hash", pkg2_poison, serialize_weights(poisoned_sd), meta2_poison, True))

    else:
        raise ValueError(f"UNKNOWN_SCENARIO_ID: {scenario_id!r}")

    # Execute verification gate for every submission
    accepted_pkgs: list[ClientUpdatePackage] = []
    audit_events: list[UpdateAuditEvent] = []
    reject_codes: list[str] = []
    quarantined_count = 0

    for role, pkg, payload_bytes, meta, _ in submissions:
        outcome, verified_pkg = gate.verify_submission(
            update=pkg,
            payload_bytes=payload_bytes,
            metadata=meta,
        )
        audit_events.append(
            UpdateAuditEvent(
                model_label=model_label,
                scenario_id=scenario_id,
                defense_mode=defense_mode,
                ledger_backend=backend_name,
                round_id=round_id,
                client_id=pkg.client_id,
                update_id=pkg.update_id,
                submission_role=role,
                accepted=outcome.accepted,
                status_code=outcome.status_code,
                rejection_layer=outcome.rejection_layer,
                reason=outcome.reason,
                ledger_tx_id=outcome.ledger_tx_id,
                triggered_rules=outcome.triggered_rules,
            )
        )
        if outcome.accepted and verified_pkg is not None:
            accepted_pkgs.append(verified_pkg)
        else:
            reject_codes.append(outcome.status_code)
            if outcome.status_code == "QUARANTINE_SUSPECTED_POISONING":
                quarantined_count += 1

    # Aggregate accepted updates via canonical C2 FedAvg on a detached model copy
    eval_model = deepcopy(base_model)
    if len(accepted_pkgs) >= min_fit_clients:
        ref_state = _clone_cpu_float32_state(base_model.state_dict())
        new_state = fedavg(accepted_pkgs, reference_state=ref_state)
        eval_model.load_state_dict(new_state, strict=True)
        round_status = "completed"
        total_samples = sum(p.num_samples for p in accepted_pkgs)
    else:
        round_status = "round_failed"
        total_samples = 0

    after_snapshot, _ = evaluate_model_snapshot(
        eval_model,
        x_eval,
        y_eval,
        temperature=temperature,
    )

    delta_fpr = (
        (after_snapshot.benign_fpr - before_snapshot.benign_fpr)
        if (after_snapshot.benign_fpr is not None and before_snapshot.benign_fpr is not None)
        else None
    )
    delta_fnr = {
        c: (
            (after_snapshot.per_class_fnr[c] - before_snapshot.per_class_fnr[c])
            if (after_snapshot.per_class_fnr[c] is not None and before_snapshot.per_class_fnr[c] is not None)
            else None
        )
        for c in CLASS_ORDER_MULTICLASS
    }

    result = RoundScenarioResult(
        model_label=model_label,
        model_id=base_model.model_id,
        model_version=base_model.model_version,
        scenario_id=scenario_id,
        scenario_group=scenario_group,
        defense_mode=defense_mode,
        ledger_backend=backend_name,
        round_id=round_id,
        round_status=round_status,
        total_submissions=len(submissions),
        accepted_clients=len(accepted_pkgs),
        rejected_submissions=len(submissions) - len(accepted_pkgs),
        quarantined_submissions=quarantined_count,
        total_samples_aggregated=total_samples,
        reject_codes=tuple(reject_codes),
        global_hash_changed=after_snapshot.global_model_hash != before_snapshot.global_model_hash,
        before=before_snapshot,
        after=after_snapshot,
        delta_accuracy=after_snapshot.accuracy - before_snapshot.accuracy,
        delta_macro_f1=after_snapshot.macro_f1 - before_snapshot.macro_f1,
        delta_benign_fpr=delta_fpr,
        delta_per_class_fnr=delta_fnr,
    )
    return result, audit_events
