
"""C2 Week 4: sample-weighted FedAvg for PyTorch state_dicts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from src.fl.contracts import ClientUpdatePackage
from src.fl.validation import UpdateValidationError


def fedavg(
    updates: Sequence[ClientUpdatePackage],
    *,
    reference_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Aggregate client state_dicts using sample-weighted FedAvg.

    Accumulation uses float64 and the returned tensors are CPU float32.
    """

    if not updates:
        raise UpdateValidationError("NO_VALID_UPDATES")

    total_samples = 0

    for update in updates:
        if (
            not isinstance(update.num_samples, int)
            or isinstance(update.num_samples, bool)
            or update.num_samples <= 0
        ):
            raise UpdateValidationError("INVALID_NUM_SAMPLES")

        total_samples += update.num_samples

    if total_samples <= 0:
        raise UpdateValidationError("INVALID_TOTAL_SAMPLES")

    reference_keys = list(reference_state.keys())
    result: dict[str, torch.Tensor] = {}

    for key in reference_keys:
        reference = reference_state[key]

        if not isinstance(reference, torch.Tensor):
            raise UpdateValidationError(f"INVALID_REFERENCE_TENSOR:{key}")

        accumulator = torch.zeros(
            reference.shape,
            dtype=torch.float64,
            device="cpu",
        )

        for update in updates:
            state = update.updated_state_dict

            if list(state.keys()) != reference_keys:
                raise UpdateValidationError("STATE_DICT_KEYS_MISMATCH")

            tensor = state[key]

            if not isinstance(tensor, torch.Tensor):
                raise UpdateValidationError(f"INVALID_TENSOR:{key}")

            if tensor.shape != reference.shape:
                raise UpdateValidationError(f"TENSOR_SHAPE_MISMATCH:{key}")

            if tensor.dtype != torch.float32:
                raise UpdateValidationError(f"TENSOR_DTYPE_MISMATCH:{key}")

            if tensor.device.type != "cpu":
                raise UpdateValidationError(f"TENSOR_DEVICE_MISMATCH:{key}")

            if not tensor.is_contiguous():
                raise UpdateValidationError(f"TENSOR_NOT_CONTIGUOUS:{key}")

            if not torch.isfinite(tensor).all().item():
                raise UpdateValidationError(f"NON_FINITE_TENSOR:{key}")

            weight = update.num_samples / total_samples
            accumulator.add_(tensor.to(torch.float64), alpha=weight)

        aggregated = accumulator.to(torch.float32).contiguous()

        if not torch.isfinite(aggregated).all().item():
            raise UpdateValidationError(f"NON_FINITE_AGGREGATE:{key}")

        result[key] = aggregated

    return result
