"""client_io.py - helpers for B3 (Flower client) / C1 (dataloader) to read W04-B1 partitions.

A client file holds sorted int64 keys: key = (source_id << 32) | source_line (0-based line
number in the raw file, same convention as can_parser.py). source_id order is stored in
partition_map.json['sources'].

    keys = load_client_keys("data/partitions/v1/label_K5_a0.5_nsiid_seed42", 0)
    source_ids, lines = decode_keys(keys)
    # then select those (source_file, source_line) rows from the preprocessed/tensor table
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def decode_keys(keys: np.ndarray):
    keys = np.asarray(keys, dtype=np.int64)
    return (keys >> 32).astype(np.uint8), (keys & 0xFFFFFFFF).astype(np.int64)


def load_partition_map(scenario_dir) -> dict:
    return json.loads((Path(scenario_dir) / "partition_map.json").read_text())


def load_client_keys(scenario_dir, client: int) -> np.ndarray:
    pm = load_partition_map(scenario_dir)
    if not 0 <= client < pm["num_clients"]:
        raise IndexError(f"client {client} out of range 0..{pm['num_clients'] - 1}")
    return np.load(Path(scenario_dir) / pm["clients"][client]["file"])
