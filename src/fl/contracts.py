
"""C2 Week 4: FL package contracts (A1 G3/G4).

Transport-independent data structures for Server <-> Client exchange.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import torch


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class GlobalWeightsPackage:
    """G3: Global weights sent from FL Server to a client."""

    task_id: str
    round_id: int
    model_id: str
    model_version: str
    model_signature: str
    global_state_dict: dict[str, torch.Tensor]
    global_model_hash: str
    local_epochs: int
    batch_size: int
    learning_rate: float
    sent_at_utc: str = field(default_factory=utc_now_iso)


@dataclass
class ClientUpdatePackage:
    """G4: Client model update sent to the FL Server."""

    task_id: str
    round_id: int
    client_id: str
    update_id: str
    model_id: str
    model_version: str
    model_signature: str
    updated_state_dict: dict[str, torch.Tensor]
    num_samples: int
    weights_sha256: str
    nonce: str
    local_metrics: dict[str, Any] = field(default_factory=dict)
    submitted_at_utc: str = field(default_factory=utc_now_iso)
