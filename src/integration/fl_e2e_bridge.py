"""SGOD-P2-W05 FL End-to-End Integration Bridge (A2 <-> B2/B3 <-> C2 <-> C3).

Provides a clean, standalone end-to-end round orchestrator that:
1. Initializes C2 FLServer from a frozen W05-A2 checkpoint (23f or 22f) and emits G3.
2. Transports G3 through C3 sgod-torch-bin-v1 (encode_global_package / decode_global_package)
   and restores PyTorch registration key order via reorder_state_dict_for_model().
3. Converts each client's raw 18f stream + timestamps + source_files into scaled 23f/22f
   tensors using W05-A2's transform_18f_stream_to_profile() and checkpoint scaler_stats.
4. Runs local PyTorch MLP fit while accounting for exact unique trained samples (n_k),
   preventing inflated num_samples when batch limits are enabled.
5. Encodes/decodes G4 through C3 (encode_client_update / decode_client_update), restores
   canonical key order, verifies weights_sha256 with C2 FLServer, and finalizes FedAvg.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.w05_a2.feature_profiles import transform_18f_stream_to_profile
from models.w05_a2.mlp_model import (
    MLPBaseline,
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    verify_checkpoint,
)
from src.fl.contracts import ClientUpdatePackage, GlobalWeightsPackage
from src.fl.server import FLServer
from src.fl.transport import (
    decode_client_update,
    decode_global_package,
    encode_client_update,
    encode_global_package,
)


@dataclass(frozen=True)
class ClientStreamInput:
    """Raw 18f client partition stream ordered chronologically per source_file."""

    client_id: str
    x_18: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray
    source_files: Sequence[str]


def prepare_client_profile_tensors(
    client_input: ClientStreamInput,
    feature_profile: str,
    scaler_stats: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw 18f client stream to scaled 23f or 22f float32 tensors."""
    x_profile = transform_18f_stream_to_profile(
        client_input.x_18,
        client_input.timestamps,
        client_input.source_files,
        feature_profile,
        scaler_stats=scaler_stats,
    )
    y_arr = np.asarray(client_input.y, dtype=np.int64)
    if y_arr.ndim != 1 or len(y_arr) != x_profile.shape[0]:
        raise ValueError(f"Label shape mismatch for {client_input.client_id}: {y_arr.shape} vs {x_profile.shape}")
    if len(y_arr) < 1:
        raise ValueError(f"Empty client partition for {client_input.client_id}")
    return x_profile, y_arr


def _compute_local_class_weights(y: np.ndarray, num_classes: int = 5) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def run_local_mlp_fit(
    model: MLPBaseline,
    global_pkg: GlobalWeightsPackage,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
    max_train_batches: int | None = None,
) -> tuple[OrderedDict[str, torch.Tensor], int, dict[str, float]]:
    """Train local MLP from G3 weights and return (state_dict, exact_unique_n_k, metrics)."""
    expected_keys = list(model.state_dict().keys())
    reordered_global = reorder_state_dict_for_model(global_pkg.global_state_dict, expected_keys)
    model.load_state_dict(reordered_global, strict=True)

    torch.manual_seed(seed)
    n_total = len(y_train)
    indices = torch.arange(n_total, dtype=torch.int64)
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64)),
        indices,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(dataset, batch_size=global_pkg.batch_size, shuffle=True, generator=gen)

    criterion = nn.CrossEntropyLoss(weight=_compute_local_class_weights(y_train, model.config.num_classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=global_pkg.learning_rate)

    seen_indices: set[int] = set()
    total_loss = 0.0
    total_seen_steps = 0

    model.train()
    for _ in range(global_pkg.local_epochs):
        for batch_idx, (bx, by, bidx) in enumerate(loader):
            if max_train_batches is not None and batch_idx >= max_train_batches:
                break
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            batch_n = int(by.shape[0])
            total_loss += float(loss.item()) * batch_n
            total_seen_steps += batch_n
            seen_indices.update(int(i) for i in bidx.tolist())

    actual_num_samples = len(seen_indices)
    if actual_num_samples <= 0:
        raise ValueError("No training samples were processed during local fit.")

    updated_sd = OrderedDict(
        (k, v.detach().cpu().to(dtype=torch.float32).contiguous()) for k, v in model.state_dict().items()
    )
    metrics = {
        "train_loss": total_loss / max(total_seen_steps, 1),
        "partition_size": float(n_total),
        "unique_samples_trained": float(actual_num_samples),
    }
    return updated_sd, actual_num_samples, metrics


def build_g4_update_package(
    global_pkg: GlobalWeightsPackage,
    client_id: str,
    updated_sd: OrderedDict[str, torch.Tensor],
    num_samples: int,
    local_metrics: dict[str, Any],
    *,
    nonce: str | None = None,
) -> ClientUpdatePackage:
    """Create a C2-compatible G4 ClientUpdatePackage with canonical A2/C2 state_dict SHA-256."""
    weights_sha = compute_state_dict_sha256(updated_sd)
    return ClientUpdatePackage(
        task_id=global_pkg.task_id,
        round_id=global_pkg.round_id,
        client_id=client_id,
        update_id=f"{global_pkg.task_id}-r{global_pkg.round_id}-{client_id}",
        model_id=global_pkg.model_id,
        model_version=global_pkg.model_version,
        model_signature=global_pkg.model_signature,
        updated_state_dict=dict(updated_sd),
        num_samples=int(num_samples),
        weights_sha256=weights_sha,
        nonce=nonce or f"nonce-{global_pkg.round_id}-{client_id}",
        local_metrics=dict(local_metrics),
    )


def transport_and_submit_g4(
    server: FLServer,
    update_pkg: ClientUpdatePackage,
    expected_keys: Sequence[str],
) -> tuple[bool, int]:
    """Round-trip G4 through C3 transport, restore PyTorch key order, and submit to C2 FLServer."""
    envelope = encode_client_update(update_pkg)
    payload_bytes = len(envelope["weights"])
    decoded = decode_client_update(envelope)
    decoded.updated_state_dict = dict(reorder_state_dict_for_model(decoded.updated_state_dict, expected_keys))
    accepted = server.submit_update(decoded)
    return accepted, payload_bytes


def run_fl_e2e_round(
    checkpoint_path: str | Path,
    clients: Sequence[ClientStreamInput],
    *,
    task_id: str = "sgod-w05-fl-e2e",
    local_epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    min_fit_clients: int = 2,
    seed: int = 42,
    max_train_batches: int | None = None,
    round_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one full E2E FL round across A2 checkpoint, B2/B3 stream fit, C3 transport, and C2 FedAvg."""
    ckpt = Path(checkpoint_path)
    base_model, meta = verify_checkpoint(ckpt, require_frozen=True, verify_sha256=True)
    feature_profile = str(meta["feature_profile"])
    scaler_stats = meta["scaler_stats"]
    if not isinstance(scaler_stats, dict):
        raise TypeError(f"Checkpoint {ckpt} is missing validated scaler_stats dict for profile {feature_profile}")
    expected_keys = list(meta["state_dict_keys"])

    server = FLServer(
        task_id=task_id,
        checkpoint_path=ckpt,
        min_fit_clients=min_fit_clients,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        round_log_path=round_log_path,
    )
    hash_before = server.global_model_hash

    g3_raw = server.create_global_package()
    g3_envelope = encode_global_package(g3_raw)
    g3_decoded = decode_global_package(g3_envelope)
    g3_decoded.global_state_dict = dict(reorder_state_dict_for_model(g3_decoded.global_state_dict, expected_keys))

    client_logs: list[dict[str, Any]] = []
    for idx, client_in in enumerate(clients):
        x_profile, y_arr = prepare_client_profile_tensors(client_in, feature_profile, scaler_stats)
        local_model = MLPBaseline(base_model.config)
        updated_sd, actual_n_k, local_metrics = run_local_mlp_fit(
            local_model,
            g3_decoded,
            x_profile,
            y_arr,
            seed=seed + idx,
            max_train_batches=max_train_batches,
        )
        g4_pkg = build_g4_update_package(
            g3_decoded,
            client_in.client_id,
            updated_sd,
            actual_n_k,
            local_metrics,
        )
        accepted, payload_bytes = transport_and_submit_g4(server, g4_pkg, expected_keys)
        client_logs.append(
            {
                "client_id": client_in.client_id,
                "num_samples": actual_n_k,
                "partition_size": len(y_arr),
                "weights_sha256": g4_pkg.weights_sha256,
                "c3_payload_bytes": payload_bytes,
                "accepted": accepted,
                "train_loss": local_metrics["train_loss"],
            }
        )

    round_result = server.finalize_round()
    return {
        "task_id": task_id,
        "feature_profile": feature_profile,
        "checkpoint": ckpt.name,
        "global_model_hash_before": hash_before,
        "global_model_hash_after": server.global_model_hash,
        "round_result": round_result,
        "clients": client_logs,
        "rejected_updates": list(server.rejected_updates),
    }
