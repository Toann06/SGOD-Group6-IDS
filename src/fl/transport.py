"""Wire adapters for FL package weight payloads.

The returned envelope is transport-neutral: a network layer can carry its
metadata fields and the opaque ``weights`` bytes as separate fields.
"""

from __future__ import annotations

from typing import Any

import torch

from src.federated.serialization import deserialize_weights, serialize_weights
from src.fl.contracts import ClientUpdatePackage, GlobalWeightsPackage


def _validate_fl_state(state: dict[str, torch.Tensor]) -> None:
    """Enforce the shared FL contract before weights cross the package boundary."""
    for name, tensor in state.items():
        if tensor.dtype != torch.float32:
            raise ValueError(f"FL tensor '{name}' must use torch.float32")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"FL tensor '{name}' contains non-finite values")


def encode_global_package(package: GlobalWeightsPackage) -> dict[str, Any]:
    """Encode a server-to-client G3 package for transport."""
    _validate_fl_state(package.global_state_dict)
    return {
        "type": "global_weights",
        "task_id": package.task_id,
        "round_id": package.round_id,
        "model_id": package.model_id,
        "model_version": package.model_version,
        "model_signature": package.model_signature,
        "global_model_hash": package.global_model_hash,
        "local_epochs": package.local_epochs,
        "batch_size": package.batch_size,
        "learning_rate": package.learning_rate,
        "sent_at_utc": package.sent_at_utc,
        "weights": serialize_weights(package.global_state_dict),
    }


def decode_global_package(envelope: dict[str, Any]) -> GlobalWeightsPackage:
    """Decode a received server-to-client G3 envelope."""
    if envelope.get("type") != "global_weights":
        raise ValueError("Expected a global_weights envelope")
    state = deserialize_weights(envelope["weights"])
    _validate_fl_state(state)
    return GlobalWeightsPackage(
        task_id=envelope["task_id"], round_id=envelope["round_id"],
        model_id=envelope["model_id"], model_version=envelope["model_version"],
        model_signature=envelope["model_signature"],
        global_state_dict=state,
        global_model_hash=envelope["global_model_hash"],
        local_epochs=envelope["local_epochs"], batch_size=envelope["batch_size"],
        learning_rate=envelope["learning_rate"], sent_at_utc=envelope["sent_at_utc"],
    )


def encode_client_update(package: ClientUpdatePackage) -> dict[str, Any]:
    """Encode a client-to-server G4 package for transport."""
    _validate_fl_state(package.updated_state_dict)
    return {
        "type": "client_update", "task_id": package.task_id,
        "round_id": package.round_id, "client_id": package.client_id,
        "update_id": package.update_id, "model_id": package.model_id,
        "model_version": package.model_version,
        "model_signature": package.model_signature,
        "num_samples": package.num_samples,
        "weights_sha256": package.weights_sha256, "nonce": package.nonce,
        "local_metrics": package.local_metrics,
        "submitted_at_utc": package.submitted_at_utc,
        "weights": serialize_weights(package.updated_state_dict),
    }


def decode_client_update(envelope: dict[str, Any]) -> ClientUpdatePackage:
    """Decode a received client-to-server G4 envelope."""
    if envelope.get("type") != "client_update":
        raise ValueError("Expected a client_update envelope")
    state = deserialize_weights(envelope["weights"])
    _validate_fl_state(state)
    return ClientUpdatePackage(
        task_id=envelope["task_id"], round_id=envelope["round_id"],
        client_id=envelope["client_id"], update_id=envelope["update_id"],
        model_id=envelope["model_id"], model_version=envelope["model_version"],
        model_signature=envelope["model_signature"],
        updated_state_dict=state,
        num_samples=envelope["num_samples"],
        weights_sha256=envelope["weights_sha256"], nonce=envelope["nonce"],
        local_metrics=envelope["local_metrics"],
        submitted_at_utc=envelope["submitted_at_utc"],
    )
