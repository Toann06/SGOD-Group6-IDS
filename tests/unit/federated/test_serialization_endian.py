"""Byte-level checks for the canonical little-endian tensor representation."""

import json
import struct

import numpy as np
import torch

from src.federated.serialization import serialize_weights


def _tensor_data(payload: bytes) -> tuple[dict, bytes]:
    metadata_length = struct.unpack(">I", payload[40:44])[0]
    metadata_start = 44
    metadata_end = metadata_start + metadata_length
    metadata = json.loads(payload[metadata_start:metadata_end].decode("utf-8"))
    return metadata, payload[metadata_end:]


def test_multibyte_tensor_payload_uses_canonical_little_endian() -> None:
    state = {
        "float": torch.tensor([1.0, -2.5], dtype=torch.float32),
        "integer": torch.tensor([0x01020304], dtype=torch.int32),
    }

    metadata, tensor_bytes = _tensor_data(serialize_weights(state))

    # Names are serialized in lexical order: float first, then integer.
    assert [entry["name"] for entry in metadata["tensors"]] == ["float", "integer"]
    assert tensor_bytes == bytes.fromhex("0000803f000020c004030201")


def test_little_endian_payload_can_be_interpreted_by_big_endian_receiver() -> None:
    state = {"weight": torch.tensor([1.0, -2.5], dtype=torch.float32)}
    _, tensor_bytes = _tensor_data(serialize_weights(state))

    # Simulate a big-endian receiver: parse the wire's explicit little-endian
    # values, then copy them into its native big-endian representation.
    big_endian_values = np.frombuffer(tensor_bytes, dtype="<f4").astype(">f4")

    assert big_endian_values.tolist() == [1.0, -2.5]
    assert big_endian_values.tobytes() == bytes.fromhex("3f800000c0200000")
