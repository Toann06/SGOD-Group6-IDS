"""Adapter from B1 materialized client folders to the W05 A2/C2/C3 bridge input."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .real_data_client import Partition, load_partition


@dataclass(frozen=True)
class B1ClientStream:
    """Ordered raw 18f frames plus metadata required for causal feature construction."""

    client_id: str
    partition: Partition
    timestamps: np.ndarray
    source_files: tuple[str, ...]
    source_lines: np.ndarray


def load_b1_client_stream(directory: str | Path, client_id: str) -> B1ClientStream:
    """Read B1's pre-partitioned train folder without reshuffling or repartitioning it."""
    partition = load_partition(directory)
    metadata_path = Path(directory) / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata.csv in {directory}")
    timestamps: list[float] = []
    source_files: list[str] = []
    source_lines: list[int] = []
    mapped_labels: list[int] = []
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "source_file", "source_line", "mapped_label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"metadata.csv must contain {sorted(required)}")
        for row in reader:
            try:
                timestamp = float(row["timestamp"])
                source_line = int(row["source_line"])
                mapped_label = int(row["mapped_label"])
            except (TypeError, ValueError) as exc:
                raise ValueError("metadata.csv contains invalid timestamp, source_line, or mapped_label") from exc
            source_file = str(row["source_file"] or "")
            if not np.isfinite(timestamp) or not source_file or source_line < 0 or mapped_label not in range(5):
                raise ValueError("metadata.csv violates timestamp/source_file/source_line/mapped_label contract")
            timestamps.append(timestamp)
            source_files.append(source_file)
            source_lines.append(source_line)
            mapped_labels.append(mapped_label)
    if len(timestamps) != partition.rows:
        raise ValueError(f"metadata rows={len(timestamps)} does not match partition rows={partition.rows}")
    if not np.array_equal(np.asarray(mapped_labels, dtype=np.int64), np.asarray(partition.y, dtype=np.int64)):
        raise ValueError("metadata mapped_label does not match y.npy")
    return B1ClientStream(
        client_id=client_id,
        partition=partition,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        source_files=tuple(source_files),
        source_lines=np.asarray(source_lines, dtype=np.int64),
    )
