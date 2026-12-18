
"""C2 Week 4: validation for incoming FL client updates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from models.w04_a2 import compute_state_dict_sha256
from src.fl.contracts import ClientUpdatePackage


class UpdateValidationError(ValueError):
    """Raised when a client update violates the FL contract."""


class UpdateValidator:
    """Validate G4 updates against the active A2 model."""

    def __init__(
        self,
        *,
        task_id: str,
        model: torch.nn.Module,
        round_id: int,
    ) -> None:
        self.task_id = task_id
        self.model = model
        self.round_id = round_id
        self.model_id = model.model_id
        self.model_version = model.model_version
        self.model_signature = model.compute_model_signature()
        self.expected_state = model.export_cpu_state_dict()
        self.accepted_clients: set[tuple[str, int, str]] = set()

    def validate(self, update: ClientUpdatePackage) -> None:
        """Validate an update. Does not mutate the model or accepted set."""

        if not isinstance(update, ClientUpdatePackage):
            raise UpdateValidationError("INVALID_PACKAGE_TYPE")

        if update.task_id != self.task_id:
            raise UpdateValidationError("TASK_ID_MISMATCH")

        if (
            isinstance(update.round_id, bool)
            or not isinstance(update.round_id, int)
            or update.round_id != self.round_id
        ):
            raise UpdateValidationError("ROUND_ID_MISMATCH")

        if update.model_id != self.model_id:
            raise UpdateValidationError("MODEL_ID_MISMATCH")

        if update.model_version != self.model_version:
            raise UpdateValidationError("MODEL_VERSION_MISMATCH")

        if update.model_signature != self.model_signature:
            raise UpdateValidationError("MODEL_SIGNATURE_MISMATCH")

        if not isinstance(update.client_id, str) or not update.client_id.strip():
            raise UpdateValidationError("INVALID_CLIENT_ID")

        if not isinstance(update.num_samples, int) or isinstance(
            update.num_samples, bool
        ) or update.num_samples <= 0:
            raise UpdateValidationError("INVALID_NUM_SAMPLES")

        if not isinstance(update.update_id, str) or not update.update_id.strip():
            raise UpdateValidationError("INVALID_UPDATE_ID")

        if not isinstance(update.nonce, str) or not update.nonce.strip():
            raise UpdateValidationError("INVALID_NONCE")

        if not isinstance(update.weights_sha256, str):
            raise UpdateValidationError("INVALID_WEIGHTS_HASH")

        state = update.updated_state_dict

        if not isinstance(state, Mapping):
            raise UpdateValidationError("INVALID_STATE_DICT")

        if list(state.keys()) != list(self.expected_state.keys()):
            raise UpdateValidationError("STATE_DICT_KEYS_MISMATCH")

        for key, expected in self.expected_state.items():
            tensor = state[key]

            if not isinstance(tensor, torch.Tensor):
                raise UpdateValidationError(f"INVALID_TENSOR:{key}")

            if tensor.shape != expected.shape:
                raise UpdateValidationError(f"TENSOR_SHAPE_MISMATCH:{key}")

            if tensor.dtype != torch.float32:
                raise UpdateValidationError(f"TENSOR_DTYPE_MISMATCH:{key}")

            if tensor.device.type != "cpu":
                raise UpdateValidationError(f"TENSOR_DEVICE_MISMATCH:{key}")

            if not tensor.is_contiguous():
                raise UpdateValidationError(f"TENSOR_NOT_CONTIGUOUS:{key}")

            if not torch.isfinite(tensor).all().item():
                raise UpdateValidationError(f"NON_FINITE_TENSOR:{key}")

        actual_hash = compute_state_dict_sha256(state)

        if actual_hash != update.weights_sha256:
            raise UpdateValidationError("WEIGHTS_HASH_MISMATCH")

        identity = (update.task_id, update.round_id, update.client_id)

        if identity in self.accepted_clients:
            raise UpdateValidationError("DUPLICATE_CLIENT_UPDATE")

    def mark_accepted(self, update: ClientUpdatePackage) -> None:
        """Mark a previously validated update as accepted."""

        self.accepted_clients.add(
            (update.task_id, update.round_id, update.client_id)
        )

    def reset_round(self, round_id: int) -> None:
        """Move validator to another round and clear deduplication state."""

        if (
            isinstance(round_id, bool)
            or not isinstance(round_id, int)
            or round_id <= self.round_id
        ):
            raise ValueError("NEW_ROUND_MUST_BE_GREATER")

        self.round_id = round_id
        self.accepted_clients.clear()
