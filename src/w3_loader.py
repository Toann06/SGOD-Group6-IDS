"""PyTorch Dataset for a single W3-C1 hcrl_frame_18 export split."""
from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right
from collections import Counter
from operator import index as as_index
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID
from src.preprocessing.segment_utils import GAP_SECONDS
from src.w3_c1 import METADATA, MULTICLASS, SPLITS


class W3Dataset(Dataset):
    """Yield (frame, label), or (causal window, last-frame label) for a given length."""

    def __init__(self, run_dir: Path, split: str, sequence_length: int | None = None):
        if split not in SPLITS:
            raise ValueError(f"Expected one of {SPLITS}, got {split!r}")
        if sequence_length is not None:
            if isinstance(sequence_length, bool) or as_index(sequence_length) < 1:
                raise ValueError("sequence_length must be positive")
            sequence_length = as_index(sequence_length)
        self.split = split
        self.sequence_length = sequence_length
        folder = Path(run_dir) / split
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError(f"{folder}: invalid report.json structure")
        required_keys = (
            "schema_version", "profile", "rows", "feature_order", "n_features",
            "label_mode", "label_mapping", "label_counts", "X_dtype", "X_shape",
            "y_dtype", "y_shape",
        )
        missing = [key for key in required_keys if key not in report]
        if missing:
            raise ValueError(f"{folder}: missing report.json keys: {missing}")

        n_features = len(FRAME_FEATURES_WITH_ID)
        if (report["schema_version"] != "1.0.0" or report["profile"] != "hcrl_frame_18"
                or report["feature_order"] != FRAME_FEATURES_WITH_ID
                or report["n_features"] != n_features):
            raise ValueError(f"{folder}: incompatible feature schema")
        mode = report["label_mode"]
        mapping = {"Normal": 0, "Attack": 1} if mode == "binary" else MULTICLASS
        expected_source = "label" if mode == "binary" else "attack_type"
        label_mapping = report["label_mapping"]
        if (mode not in ("binary", "multiclass") or not isinstance(label_mapping, dict)
                or label_mapping.get("mode") != mode
                or label_mapping.get("source_column") != expected_source
                or label_mapping.get("mapping") != mapping):
            raise ValueError(f"{folder}: incompatible label mapping")

        count = report["rows"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{folder}: invalid row count in report.json")
        if (report["X_shape"] != [count, n_features] or report["y_shape"] != [count]
                or report["X_dtype"] != "float32" or report["y_dtype"] != "int64"):
            raise ValueError(f"{folder}: incompatible tensor metadata in report.json")

        self.label_mode = mode
        self.feature_order = tuple(FRAME_FEATURES_WITH_ID)
        self.label_mapping = dict(mapping)

        try:
            self.x = np.load(folder / "X.npy", allow_pickle=False, mmap_mode="r")
            self.y = np.load(folder / "y.npy", allow_pickle=False, mmap_mode="r")
        except (EOFError, ValueError) as exc:
            raise ValueError(f"{folder}: corrupted or invalid NPY tensor: {exc}") from exc
        if (self.x.shape != (count, n_features) or self.y.shape != (count,)
                or self.x.dtype != np.float32 or self.y.dtype != np.int64):
            raise ValueError(f"{folder}: incompatible tensor shape or dtype")
        for start in range(0, count, 65536):
            if not np.isfinite(self.x[start:start + 65536]).all():
                raise ValueError(f"{folder}: non-finite features")

        # Store one index range per continuous segment, even for overlapping windows.
        self._starts = []
        self._totals = []
        length = sequence_length or 1
        previous_source, previous_line, previous_time = None, 0, 0.0
        seen_sources = set()
        label_counts: Counter[int] = Counter()
        segment_start = rows = 0
        with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != [*METADATA, "mapped_label"]:
                raise ValueError(f"{folder}: incompatible metadata columns")
            for i, row in enumerate(reader):
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"{folder}: malformed metadata row at row {i + 1}")
                source = row["source_file"]
                line, timestamp = int(row["source_line"]), float(row["timestamp"])
                attack = row["attack_type"]
                if (not source or line < 1 or not math.isfinite(timestamp)
                        or attack not in MULTICLASS or not row["label_provenance"]):
                    raise ValueError(f"{folder}: invalid metadata at row {i + 1}")
                label = int(attack != "normal") if mode == "binary" else MULTICLASS[attack]
                if i >= count or int(row["mapped_label"]) != label or self.y[i] != label:
                    raise ValueError(f"{folder}: metadata/tensor mismatch at row {i + 1}")
                if source != previous_source:
                    if source in seen_sources:
                        raise ValueError(f"{folder}: non-contiguous source block at row {i + 1}")
                    seen_sources.add(source)
                elif line <= previous_line or timestamp < previous_time:
                    raise ValueError(f"{folder}: out-of-order observations at row {i + 1}")
                if (source != previous_source or line != previous_line + 1
                        or timestamp - previous_time > GAP_SECONDS):
                    self._add_segment(segment_start, i, length)
                    segment_start = i
                label_counts[label] += 1
                previous_source, previous_line, previous_time = source, line, timestamp
                rows = i + 1
        if rows != count:
            raise ValueError(f"{folder}: expected {count} metadata rows, got {rows}")
        expected_counts = {str(k): int(v) for k, v in label_counts.items()}
        if report["label_counts"] != expected_counts:
            raise ValueError(f"{folder}: report.json label_counts mismatch")
        self._add_segment(segment_start, rows, length)

    def _add_segment(self, start, stop, length):
        windows = stop - start - length + 1
        if windows > 0:
            self._starts.append(start)
            self._totals.append(len(self) + windows)

    def __len__(self):
        return self._totals[-1] if self._totals else 0

    def __getitem__(self, index):
        index = as_index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        segment = bisect_right(self._totals, index)
        offset = index - (self._totals[segment - 1] if segment else 0)
        start = self._starts[segment] + offset
        end = start + (self.sequence_length or 1) - 1
        sample = self.x[start] if self.sequence_length is None else self.x[start:end + 1]
        return torch.from_numpy(sample.copy()), torch.tensor(self.y[end], dtype=torch.long)
