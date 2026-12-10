"""Read-only PyTorch adapter for W3-C1's split hcrl_frame_18 artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID
from src.preprocessing.segment_utils import segment_context
from src.w3_c1 import MULTICLASS, SPLITS


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class CANFrameDataset(Dataset):
    """One split only. Default samples are (float32[18], int64 scalar).

    Optional windows have shape [sequence_length, 18], stride 1, no padding.
    Windows require explicit sequence_label='last': y is the final frame label,
    including mixed-label windows. No model-specific layout is assumed.
    """

    def __init__(self, run_dir, split, *, sequence_length=1, sequence_label=None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        _positive_int(sequence_length, "sequence_length")
        if sequence_label not in (None, "last") or (sequence_length > 1 and sequence_label != "last"):
            raise ValueError("Windows require explicit sequence_label='last'")
        self.sequence_length = sequence_length
        self.split = split
        folder = Path(run_dir) / split
        with (folder / "report.json").open(encoding="utf-8") as stream:
            report = json.load(stream)
        if not isinstance(report, dict):
            raise ValueError("report.json must be an object")
        self.feature_order = tuple(FRAME_FEATURES_WITH_ID)
        self.label_mode = report.get("label_mode")
        mapping = {"Normal": 0, "Attack": 1} if self.label_mode == "binary" else MULTICLASS
        source_column = "label" if self.label_mode == "binary" else "attack_type"
        if (report.get("schema_version") != "1.0.0"
                or report.get("profile") != "hcrl_frame_18"
                or report.get("feature_order") != list(self.feature_order)
                or report.get("n_features") != len(self.feature_order)):
            raise ValueError("Unsupported schema, profile or feature_order in report.json")
        if (self.label_mode not in ("binary", "multiclass")
                or report.get("label_mapping") != {
                    "mode": self.label_mode, "source_column": source_column, "mapping": mapping}):
            raise ValueError("Unsupported label_mapping in report.json")
        self.label_mapping = dict(mapping)
        self.num_classes = len(mapping)
        # mmap avoids copying the complete feature array into RAM.
        self._x = np.load(folder / "X.npy", mmap_mode="r", allow_pickle=False)
        self._y = np.load(folder / "y.npy", mmap_mode="r", allow_pickle=False)
        n = len(self._x) if self._x.ndim else 0
        if self._x.shape != (n, len(self.feature_order)) or self._y.shape != (n,):
            raise ValueError("Expected X shape (N,18) and y shape (N,)")
        if self._x.dtype != np.float32 or self._y.dtype != np.int64:
            raise ValueError("Expected X dtype float32 and y dtype int64")
        if (report.get("rows") != n or report.get("X_shape") != [n, 18]
                or report.get("y_shape") != [n] or report.get("X_dtype") != "float32"
                or report.get("y_dtype") != "int64"):
            raise ValueError("Tensor shape/dtype disagrees with report.json")
        # Validate in bounded chunks, including the float32 rounding of 29-bit IDs.
        for start in range(0, n, 64_000):
            x, y = self._x[start:start + 64_000], self._y[start:start + 64_000]
            if not np.isfinite(x).all() or (x != np.floor(x)).any():
                raise ValueError("X must contain finite integer-valued frame features")
            if (y < 0).any() or (y >= self.num_classes).any():
                raise ValueError("y contains labels outside label_mapping")
            dlc, payload, masks = x[:, 1], x[:, 2:10], x[:, 10:18]
            expected_masks = np.arange(8)[None, :] < dlc[:, None]
            if ((x[:, 0] < 0).any() or (x[:, 0] > np.float32(0x1fffffff)).any()
                    or (dlc < 0).any() or (dlc > 8).any()
                    or (payload < 0).any() or (payload > 255).any()
                    or not np.array_equal(masks, expected_masks)
                    or (payload[~expected_masks] != 0).any()):
                raise ValueError("X contains invalid CAN ID, DLC, payload or mask")
        metadata = pd.read_csv(folder / "metadata.csv", float_precision="round_trip")
        required = {"timestamp", "source_file", "source_line", "attack_type", "mapped_label"}
        if not required.issubset(metadata.columns) or len(metadata) != n:
            raise ValueError("metadata.csv columns/rows disagree with tensors")
        if metadata[list(required)].isna().any().any():
            raise ValueError("metadata.csv contains missing values")
        if not np.array_equal(metadata.mapped_label.to_numpy(), self._y):
            raise ValueError("metadata mapped_label disagrees with y")
        expected_labels = metadata.attack_type.map(MULTICLASS)
        if expected_labels.isna().any():
            raise ValueError("metadata contains unknown attack_type")
        if self.label_mode == "binary":
            expected_labels = expected_labels.ne(0).astype(int)
        if not np.array_equal(expected_labels.to_numpy(), self._y):
            raise ValueError("metadata attack_type disagrees with y")
        ts = pd.to_numeric(metadata.timestamp, errors="raise")
        lines = pd.to_numeric(metadata.source_line, errors="raise")
        if (not np.isfinite(ts).all() or (ts < 0).any() or not np.isfinite(lines).all()
                or (lines < 1).any() or (lines != np.floor(lines)).any()
                or metadata.duplicated(["source_file", "source_line"]).any()):
            raise ValueError("Invalid timestamp or source_line in metadata")
        if "split" in metadata and not metadata.split.eq(split).all():
            raise ValueError("metadata contains rows from another split")
        # Same source must retain physical and temporal order; never sort X/y apart.
        grouped = metadata.assign(timestamp=ts, source_line=lines).groupby("source_file", sort=False)
        if grouped.timestamp.diff().lt(0).any() or grouped.source_line.diff().le(0).any():
            raise ValueError("metadata is not in source observation order")
        length = self.sequence_length
        if length == 1:
            self._starts = None
            self._length = n
        else:
            metadata = metadata.assign(timestamp=ts, split=split,
                                       segment_id=lines.diff().ne(1).cumsum())
            # Reuse B2: source changes, gaps >1 second, split and explicit line breaks.
            keys = segment_context(metadata)[1].to_numpy()
            candidates = np.arange(max(0, n - length + 1), dtype=np.int64)
            self._starts = candidates[keys[candidates] == keys[candidates + length - 1]]
            self._length = len(self._starts)

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = index if self._starts is None else int(self._starts[index])
        end = start + self.sequence_length
        x = self._x[start] if self.sequence_length == 1 else self._x[start:end]
        # Copy only the sample: writable tensors cannot mutate read-only artifacts.
        return torch.from_numpy(np.array(x, copy=True)), torch.tensor(int(self._y[end - 1]), dtype=torch.int64)


def create_dataloader(run_dir, split, *, batch_size=64, shuffle=False,
                      sequence_length=1, sequence_label=None, generator=None, num_workers=0):
    """Batch paired samples; retain the last partial batch and allow empty splits.

    Shuffle happens after window construction, never on individual source rows.
    A seeded torch.Generator can be passed for reproducible sample order.
    """
    _positive_int(batch_size, "batch_size")
    dataset = CANFrameDataset(run_dir, split, sequence_length=sequence_length,
                              sequence_label=sequence_label)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and len(dataset) > 0,
                      drop_last=False, generator=generator, num_workers=num_workers)
