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

import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from models.w05_a2.feature_profiles import transform_18f_stream_to_profile
from models.w05_a2.mlp_model import (
    MLPBaseline,
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    verify_checkpoint,
)
from models.w06_a2.sequence_features import (
    CausalSequenceDataset,
    SequenceScalerStats,
    apply_sequence_scaler,
    build_causal_23_and_22_with_segments,
    build_causal_window_at,
    compute_segment_starts,
)
from models.w06_a2.sequence_models import (
    CANSequenceModel,
    build_sequence_model,
    reorder_state_dict_for_model as reorder_sequence_state_dict,
    verify_checkpoint as verify_sequence_checkpoint,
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
    source_lines: Sequence[int] | np.ndarray | None = None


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


def prepare_client_sequence_tensors(
    client_input: ClientStreamInput,
    feature_profile: str,
    scaler_stats: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build scaled causal sequence features using the frozen W06-A2 preprocessing contract."""
    if client_input.source_lines is None:
        raise ValueError(f"source_lines are required for sequence input: {client_input.client_id}")
    stats = SequenceScalerStats.from_dict(scaler_stats)
    if stats.feature_profile != feature_profile:
        raise ValueError(
            f"Scaler profile mismatch: checkpoint={feature_profile}, scaler={stats.feature_profile}"
        )
    x_23, x_22, segment_ids = build_causal_23_and_22_with_segments(
        client_input.x_18,
        client_input.timestamps,
        client_input.source_files,
        client_input.source_lines,
        iat_clip_max=stats.iat_clip_max,
        freq_clip_max=stats.freq_clip_max,
    )
    if feature_profile == "b2_baseline_a_23":
        x_profile = x_23
    elif feature_profile == "b2_baseline_b_22":
        x_profile = x_22
    else:
        raise ValueError(f"Unsupported W06 sequence feature profile: {feature_profile}")
    x_scaled = apply_sequence_scaler(x_profile, stats)
    y_arr = np.asarray(client_input.y, dtype=np.int64)
    if y_arr.ndim != 1 or len(y_arr) != len(x_scaled):
        raise ValueError(f"Label shape mismatch for {client_input.client_id}: {y_arr.shape} vs {x_scaled.shape}")
    if len(y_arr) < 1:
        raise ValueError(f"Empty client partition for {client_input.client_id}")
    return x_scaled, y_arr, segment_ids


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


class _IndexedSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    def __init__(self, dataset: CausalSequenceDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        x, y = self.dataset[index]
        return x, y, index


class IndexedCausalSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """Lazy strictly-causal (L, F) window dataset over a shared contiguous TRAIN array.

    Option 4 remediation: causal 23f/22f features and segment boundaries are built once
    on the contiguous TRAIN stream before partitioning; each client k trains only on its
    exact assigned target indices `train_indices` with zero val/test or future leakage.
    """

    def __init__(
        self,
        x_2d_full: np.ndarray,
        seg_starts_full: np.ndarray,
        train_indices: np.ndarray,
        y_client: np.ndarray,
        sequence_length: int = 16,
    ) -> None:
        if x_2d_full.ndim != 2:
            raise ValueError(f"Expected 2D x_2d_full, got {x_2d_full.shape}")
        if len(seg_starts_full) != len(x_2d_full):
            raise ValueError("seg_starts_full must match length of x_2d_full.")
        if len(train_indices) != len(y_client):
            raise ValueError("train_indices and y_client must have identical length.")
        if sequence_length < 2:
            raise ValueError(f"sequence_length must be >= 2, got {sequence_length}")
        self.x_2d_full = np.ascontiguousarray(x_2d_full, dtype=np.float32)
        self.seg_starts_full = np.ascontiguousarray(seg_starts_full, dtype=np.int64)
        self.train_indices = np.ascontiguousarray(train_indices, dtype=np.int64)
        self.y_client = np.ascontiguousarray(y_client, dtype=np.int64)
        self.sequence_length = int(sequence_length)

    def __len__(self) -> int:
        return len(self.train_indices)

    def __getitem__(self, pos: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        global_idx = int(self.train_indices[pos])
        win = build_causal_window_at(
            self.x_2d_full,
            self.seg_starts_full,
            global_idx,
            self.sequence_length,
        )
        return torch.from_numpy(win), torch.tensor(int(self.y_client[pos]), dtype=torch.long), pos


def build_prepartition_train_context(
    client_inputs: Sequence[ClientStreamInput],
    feature_profile: str,
    scaler_stats: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Build contiguous TRAIN 23f/22f tensors + seg_starts before slicing per B1 client.

    Preserves each client's exact target sample membership, order, labels, and n_k while
    eliminating artificial row-level sequence fragmentation (approved Option 4 protocol).
    """
    if not client_inputs:
        raise ValueError("client_inputs must not be empty.")
    stats = SequenceScalerStats.from_dict(scaler_stats)
    if stats.feature_profile != feature_profile:
        raise ValueError(
            f"Scaler profile mismatch: checkpoint={feature_profile}, scaler={stats.feature_profile}"
        )
    if feature_profile not in ("b2_baseline_a_23", "b2_baseline_b_22"):
        raise ValueError(f"Unsupported W06 sequence feature profile: {feature_profile}")

    all_sf_names = sorted({sf for ci in client_inputs for sf in ci.source_files})
    sf_to_id = {name: idx for idx, name in enumerate(all_sf_names)}

    x18_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    sl_parts: list[np.ndarray] = []
    sf_code_parts: list[np.ndarray] = []
    cid_parts: list[np.ndarray] = []
    cpos_parts: list[np.ndarray] = []

    for cid_idx, ci in enumerate(client_inputs):
        if ci.source_lines is None:
            raise ValueError(f"source_lines are required for sequence input: {ci.client_id}")
        n_k = len(ci.y)
        if n_k < 1 or len(ci.x_18) != n_k or len(ci.timestamps) != n_k or len(ci.source_lines) != n_k:
            raise ValueError(f"Length mismatch in client input {ci.client_id}")
        x18_parts.append(np.asarray(ci.x_18, dtype=np.float32))
        y_parts.append(np.asarray(ci.y, dtype=np.int64))
        ts_parts.append(np.asarray(ci.timestamps, dtype=np.float64))
        sl_parts.append(np.asarray(ci.source_lines, dtype=np.int64))
        sf_code_parts.append(np.fromiter((sf_to_id[sf] for sf in ci.source_files), dtype=np.int32, count=n_k))
        cid_parts.append(np.full(n_k, cid_idx, dtype=np.int32))
        cpos_parts.append(np.arange(n_k, dtype=np.int64))

    all_x18 = np.concatenate(x18_parts, axis=0)
    all_y = np.concatenate(y_parts, axis=0)
    all_ts = np.concatenate(ts_parts, axis=0)
    all_sl = np.concatenate(sl_parts, axis=0)
    all_sf_code = np.concatenate(sf_code_parts, axis=0)
    all_cid = np.concatenate(cid_parts, axis=0)
    all_cpos = np.concatenate(cpos_parts, axis=0)
    del x18_parts, ts_parts, sl_parts, sf_code_parts, cid_parts, cpos_parts

    order = np.lexsort((all_sl, all_sf_code))
    s_sf = all_sf_code[order]
    s_sl = all_sl[order]
    if len(order) > 1:
        dup = (s_sf[1:] == s_sf[:-1]) & (s_sl[1:] == s_sl[:-1])
        if np.any(dup):
            raise ValueError("Duplicate (source_file, source_line) detected across TRAIN partitions.")

    s_x18 = np.ascontiguousarray(all_x18[order], dtype=np.float32)
    s_y = all_y[order]
    s_ts = np.ascontiguousarray(all_ts[order], dtype=np.float64)
    s_cid = all_cid[order]
    s_cpos = all_cpos[order]
    s_source_files = [all_sf_names[int(code)] for code in s_sf]
    del all_x18, all_y, all_ts, all_sl, all_sf_code, all_cid, all_cpos, order, s_sf

    x_23, x_22, segment_ids = build_causal_23_and_22_with_segments(
        s_x18,
        s_ts,
        s_source_files,
        s_sl,
        iat_clip_max=stats.iat_clip_max,
        freq_clip_max=stats.freq_clip_max,
    )
    del s_x18, s_ts, s_sl, s_source_files

    x_profile = x_23 if feature_profile == "b2_baseline_a_23" else x_22
    x_scaled = apply_sequence_scaler(x_profile, stats)
    seg_starts = compute_segment_starts(segment_ids)
    del x_23, x_22, segment_ids

    client_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for cid_idx, y_orig in enumerate(y_parts):
        mask = s_cid == cid_idx
        global_pos = np.flatnonzero(mask)
        orig_pos = s_cpos[mask]
        train_indices = np.empty(len(y_orig), dtype=np.int64)
        train_indices[orig_pos] = global_pos
        if not np.array_equal(s_y[train_indices], y_orig):
            raise ValueError(f"Label alignment mismatch after prepartition indexing for client index {cid_idx}")
        client_pairs.append((train_indices, np.ascontiguousarray(y_orig, dtype=np.int64)))

    return x_scaled, seg_starts, client_pairs


def _train_sequence_dataset(
    model: CANSequenceModel,
    global_pkg: GlobalWeightsPackage,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor, int]],
    y_train: np.ndarray,
    *,
    seed: int = 42,
    max_train_batches: int | None = None,
) -> tuple[OrderedDict[str, torch.Tensor], int, dict[str, float]]:
    expected_keys = list(model.state_dict().keys())
    reordered_global = reorder_sequence_state_dict(global_pkg.global_state_dict, expected_keys)
    model.load_cpu_state_dict(reordered_global)

    torch.manual_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=global_pkg.batch_size,
        shuffle=True,
        generator=generator,
    )
    criterion = nn.CrossEntropyLoss(
        weight=_compute_local_class_weights(y_train, model.num_classes)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=global_pkg.learning_rate)
    seen_indices: set[int] = set()
    total_loss = 0.0
    total_seen = 0

    model.train()
    for _ in range(global_pkg.local_epochs):
        for batch_idx, (batch_x, batch_y, batch_indices) in enumerate(loader):
            if max_train_batches is not None and batch_idx >= max_train_batches:
                break
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            batch_n = int(batch_y.shape[0])
            total_loss += float(loss.item()) * batch_n
            total_seen += batch_n
            seen_indices.update(int(index) for index in batch_indices.tolist())

    actual_num_samples = len(seen_indices)
    if actual_num_samples <= 0:
        raise ValueError("No sequence training samples were processed during local fit.")

    updated_state = OrderedDict(
        (key, tensor.detach().cpu().to(dtype=torch.float32).contiguous())
        for key, tensor in model.state_dict().items()
    )
    metrics = {
        "train_loss": total_loss / max(total_seen, 1),
        "partition_size": float(len(y_train)),
        "unique_samples_trained": float(actual_num_samples),
    }
    return updated_state, actual_num_samples, metrics


def run_local_sequence_fit(
    model: CANSequenceModel,
    global_pkg: GlobalWeightsPackage,
    x_train: np.ndarray,
    y_train: np.ndarray,
    segment_ids: np.ndarray,
    *,
    seed: int = 42,
    max_train_batches: int | None = None,
) -> tuple[OrderedDict[str, torch.Tensor], int, dict[str, float]]:
    """Train one sequence client from G3 weights and return exact unique n_k."""
    dataset = _IndexedSequenceDataset(
        CausalSequenceDataset(
            x_train,
            y_train,
            segment_ids,
            sequence_length=model.sequence_length,
        )
    )
    return _train_sequence_dataset(
        model,
        global_pkg,
        dataset,
        y_train,
        seed=seed,
        max_train_batches=max_train_batches,
    )


def run_local_indexed_sequence_fit(
    model: CANSequenceModel,
    global_pkg: GlobalWeightsPackage,
    x_2d_full: np.ndarray,
    seg_starts_full: np.ndarray,
    train_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
    max_train_batches: int | None = None,
) -> tuple[OrderedDict[str, torch.Tensor], int, dict[str, float]]:
    """Train one sequence client over pre-partition causal TRAIN windows (Option 4)."""
    dataset = IndexedCausalSequenceDataset(
        x_2d_full,
        seg_starts_full,
        train_indices,
        y_train,
        sequence_length=model.sequence_length,
    )
    return _train_sequence_dataset(
        model,
        global_pkg,
        dataset,
        y_train,
        seed=seed,
        max_train_batches=max_train_batches,
    )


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
    metadata = json.loads(ckpt.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if metadata.get("model_id") in {"cnn1d_seq", "lstm_seq"}:
        base_model, meta = verify_sequence_checkpoint(
            ckpt,
            require_frozen=True,
            verify_sha256=True,
        )
    else:
        base_model, meta = verify_checkpoint(ckpt, require_frozen=True, verify_sha256=True)
    feature_profile = str(meta["feature_profile"])
    scaler_stats = meta["scaler_stats"]
    if not isinstance(scaler_stats, dict):
        raise TypeError(f"Checkpoint {ckpt} is missing validated scaler_stats dict for profile {feature_profile}")
    expected_keys = list(meta["state_dict_keys"])
    is_sequence_model = isinstance(base_model, CANSequenceModel)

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
        if is_sequence_model:
            x_profile, y_arr, segment_ids = prepare_client_sequence_tensors(
                client_in, feature_profile, scaler_stats
            )
            local_model = build_sequence_model(base_model.config)
            updated_sd, actual_n_k, local_metrics = run_local_sequence_fit(
                local_model,
                g3_decoded,
                x_profile,
                y_arr,
                segment_ids,
                seed=seed + idx,
                max_train_batches=max_train_batches,
            )
        else:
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
        "model_id": base_model.model_id,
        "model_version": base_model.model_version,
        "input_mode": base_model.input_mode,
        "feature_profile": feature_profile,
        "checkpoint": ckpt.name,
        "global_model_hash_before": hash_before,
        "global_model_hash_after": server.global_model_hash,
        "round_result": round_result,
        "clients": client_logs,
        "rejected_updates": list(server.rejected_updates),
    }
