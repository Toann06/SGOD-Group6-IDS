"""Legacy 18f local smoke client; W05 real-round execution uses A2 PR #42 bridge."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

CLASS_ORDER = ("normal", "dos", "fuzzy", "gear", "rpm")
FEATURE_ORDER = ("can_id_int", "dlc", "data_0", "data_1", "data_2", "data_3", "data_4", "data_5", "data_6", "data_7", "payload_mask_0", "payload_mask_1", "payload_mask_2", "payload_mask_3", "payload_mask_4", "payload_mask_5", "payload_mask_6", "payload_mask_7")


@dataclass(frozen=True)
class Partition:
    x: np.ndarray
    y: np.ndarray
    rows: int
    path: Path


def load_partition(directory: str | Path) -> Partition:
    directory = Path(directory)
    report_path = directory / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing report.json in {directory}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    x = np.load(directory / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(directory / "y.npy", mmap_mode="r", allow_pickle=False)
    rows = int(report["rows"])
    if report.get("profile") != "hcrl_frame_18" or report.get("n_features") != 18:
        raise ValueError("Only verified hcrl_frame_18 partitions are accepted")
    if tuple(report.get("feature_order", ())) != FEATURE_ORDER:
        raise ValueError("B1 feature_order does not match A checkpoint contract")
    mapping = report.get("label_mapping", {}).get("mapping", {})
    if mapping != {name: index for index, name in enumerate(CLASS_ORDER)}:
        raise ValueError("B1 label mapping does not match multiclass contract")
    if x.dtype != np.float32 or x.ndim != 2 or x.shape != (rows, 18):
        raise ValueError(f"Invalid X contract: {x.dtype}, {x.shape}, expected float32 ({rows},18)")
    if y.dtype != np.int64 or y.ndim != 1 or y.shape != (rows,):
        raise ValueError(f"Invalid y contract: {y.dtype}, {y.shape}, expected int64 ({rows},)")
    if not np.isfinite(x).all() or not np.isin(y, np.arange(5, dtype=np.int64)).all():
        raise ValueError("Partition contains non-finite features or labels outside [0,4]")
    return Partition(x=x, y=y, rows=rows, path=directory)


def _batches(partition: Partition, batch_size: int, max_batches: int | None) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be >= 1 when specified")
    end = partition.rows if max_batches is None else min(partition.rows, batch_size * max_batches)
    for start in range(0, end, batch_size):
        stop = min(end, start + batch_size)
        yield torch.from_numpy(np.array(partition.x[start:stop], dtype=np.float32, copy=True)), torch.from_numpy(np.array(partition.y[start:stop], dtype=np.int64, copy=True))


class TorchLocalClient:
    def __init__(self, model: nn.Module, train: Partition, client_id: str, learning_rate: float = 1e-3, seed: int = 42):
        self.model, self.train, self.client_id, self.seed = model, train, client_id, seed
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def get_parameters(self) -> list[np.ndarray]:
        return [value.detach().cpu().to(torch.float32).contiguous().numpy().copy() for value in self.model.state_dict().values()]

    def set_parameters(self, arrays: list[np.ndarray]) -> None:
        current = self.model.state_dict()
        if len(arrays) != len(current):
            raise ValueError("ERR_PARAMETER_COUNT_MISMATCH")
        incoming: dict[str, torch.Tensor] = {}
        for (key, expected), array in zip(current.items(), arrays):
            arr = np.asarray(array)
            if arr.dtype != np.float32 or tuple(arr.shape) != tuple(expected.shape) or not np.isfinite(arr).all():
                raise ValueError(f"ERR_PARAMETER_CONTRACT: {key}")
            incoming[key] = torch.from_numpy(arr.copy())
        self.model.load_state_dict(incoming, strict=True)

    @staticmethod
    def _metrics(total_loss: float, correct: int, examples: int) -> dict[str, float]:
        return {"loss": total_loss / examples, "accuracy": correct / examples}

    def fit(self, parameters: list[np.ndarray] | None = None, *, local_epochs: int = 1, batch_size: int = 512, max_batches: int | None = None):
        if parameters is not None:
            self.set_parameters(parameters)
        if local_epochs < 1:
            raise ValueError("local_epochs must be >= 1")
        # The A MLP has dropout; fix the local RNG before each fit for reproducible updates.
        torch.manual_seed(self.seed)
        self.model.train()
        unique_examples = self.train.rows if max_batches is None else min(self.train.rows, batch_size * max_batches)
        total_loss = 0.0; correct = 0; examples = 0
        for _ in range(local_epochs):
            for x_batch, y_batch in _batches(self.train, batch_size, max_batches):
                self.optimizer.zero_grad(); logits = self.model(x_batch); loss = self.loss_fn(logits, y_batch)
                loss.backward(); self.optimizer.step()
                size = int(y_batch.numel()); total_loss += float(loss.item()) * size; correct += int((logits.argmax(1) == y_batch).sum()); examples += size
        metrics = self._metrics(total_loss, correct, examples)
        metrics.update({"client_id": self.client_id, "seed": self.seed, "partition_examples": self.train.rows, "unique_samples_trained": unique_examples, "processed_examples": examples, "weight_sha256": canonical_weight_sha256(self.model)})
        return self.get_parameters(), unique_examples, metrics

    @torch.no_grad()
    def evaluate(self, partition: Partition, *, batch_size: int = 512, max_batches: int | None = None):
        self.model.eval(); total_loss = 0.0; correct = 0; examples = 0
        for x_batch, y_batch in _batches(partition, batch_size, max_batches):
            logits = self.model(x_batch); loss = self.loss_fn(logits, y_batch); size = int(y_batch.numel())
            total_loss += float(loss.item()) * size; correct += int((logits.argmax(1) == y_batch).sum()); examples += size
        metrics = self._metrics(total_loss, correct, examples)
        metrics.update({"client_id": self.client_id, "partition_examples": partition.rows, "processed_examples": examples})
        return metrics["loss"], examples, metrics


def canonical_weight_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256(); digest.update(b"sgod-torch-bin-v1|")
    for key, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().to(torch.float32).contiguous().numpy().astype("<f4", copy=False)
        digest.update(f"{key}|{value.ndim}|{tuple(value.shape)}|float32|".encode())
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()
