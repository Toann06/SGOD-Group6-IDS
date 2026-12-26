"""
Deterministic Model Weights Serialization and Deserialization Utility.

Provides versioned, checksum-verified binary serialization and deserialization for
PyTorch model state_dicts. Canonical tensor ordering and little-endian tensor bytes
define a deterministic representation for the same names, dtypes, shapes, and values.
Cross-architecture behavior is designed into the format but is not yet verified on a
big-endian host.

Format Specification (Version 1):
----------------------------------
Bytes 0-3:   Magic Header (b"SGOD")
Bytes 4-7:   Format Version (Big-endian uint32, e.g. 1)
Bytes 8-39:  SHA-256 Checksum (32 bytes, covering metadata length, metadata JSON, and tensor bytes)
Bytes 40-43: JSON Metadata Length (Big-endian uint32)
Bytes 44...: JSON Metadata (UTF-8 encoded, sorted keys, compact separators, no NaN/Infinity)
Following:   Canonical little-endian contiguous CPU tensor bytes (concatenated in lexicographical tensor name order)
"""

import json
import hashlib
import struct
from typing import Dict, List, Any
import torch
import numpy as np


class SerializationError(Exception):
    """Custom exception raised for serialization or deserialization failures."""
    pass


MAGIC_HEADER = b"SGOD"
FORMAT_VERSION = 1

SUPPORTED_DTYPES = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}

NAME_TO_DTYPE = {v: k for k, v in SUPPORTED_DTYPES.items()}


def _validate_tensor(name: str, tensor: Any) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise SerializationError(f"Tensor '{name}' is not a torch.Tensor (got {type(tensor)}).")
    if tensor.is_sparse:
        raise SerializationError(f"Sparse tensor '{name}' is not supported.")
    if tensor.is_quantized:
        raise SerializationError(f"Quantized tensor '{name}' is not supported.")
    if hasattr(tensor, "is_nested") and tensor.is_nested:
        raise SerializationError(f"Nested tensor '{name}' is not supported.")
    if tensor.dtype not in SUPPORTED_DTYPES:
        raise SerializationError(
            f"Unsupported tensor dtype '{tensor.dtype}' for tensor '{name}'. "
            f"Allowed dtypes: {list(SUPPORTED_DTYPES.values())}"
        )


def serialize_weights(state_dict: Dict[str, torch.Tensor]) -> bytes:
    """Serialize a PyTorch model state_dict into a deterministic, versioned, checksum-verified byte string."""
    if not isinstance(state_dict, dict):
        raise SerializationError(f"state_dict must be a dictionary, got {type(state_dict)}.")
    if len(state_dict) == 0:
        raise SerializationError("state_dict is empty. Cannot serialize zero tensors.")

    tensor_metadata: List[Dict[str, Any]] = []
    tensor_buffers: List[bytes] = []

    if any(not isinstance(name, str) or not name for name in state_dict):
        raise SerializationError("Tensor names must be non-empty strings.")
    sorted_keys = sorted(state_dict.keys())

    for name in sorted_keys:
        tensor = state_dict[name]
        _validate_tensor(name, tensor)

        cpu_tensor = tensor.detach().cpu().contiguous()
        # Tensor payloads use canonical little-endian bytes, regardless of host.
        if cpu_tensor.dtype == torch.bfloat16:
            raw_bytes = cpu_tensor.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        else:
            array = cpu_tensor.numpy()
            raw_bytes = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        byte_length = len(raw_bytes)

        meta = {
            "name": name,
            "dtype": SUPPORTED_DTYPES[cpu_tensor.dtype],
            "shape": list(cpu_tensor.shape),
            "byte_length": byte_length,
        }
        tensor_metadata.append(meta)
        tensor_buffers.append(raw_bytes)

    metadata_dict = {
        "version": FORMAT_VERSION,
        "tensors": tensor_metadata,
    }

    try:
        metadata_json = json.dumps(
            metadata_dict,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except ValueError as e:
        raise SerializationError(f"Metadata contains NaN or Infinity, which is prohibited: {e}")

    metadata_bytes = metadata_json.encode("utf-8")
    metadata_len = len(metadata_bytes)
    concatenated_tensors = b"".join(tensor_buffers)

    hasher = hashlib.sha256()
    hasher.update(struct.pack(">I", metadata_len))
    hasher.update(metadata_bytes)
    hasher.update(concatenated_tensors)
    checksum = hasher.digest()

    header = struct.pack(">4sI32sI", MAGIC_HEADER, FORMAT_VERSION, checksum, metadata_len)
    return header + metadata_bytes + concatenated_tensors



def deserialize_weights(payload: bytes) -> Dict[str, torch.Tensor]:
    """Deserialize a binary payload back into a PyTorch state_dict on CPU."""
    if not isinstance(payload, bytes):
        raise SerializationError(f"Payload must be bytes, got {type(payload)}.")

    min_header_size = 44
    if len(payload) < min_header_size:
        raise SerializationError(
            f"Payload is truncated (length {len(payload)} bytes is less than minimum header size {min_header_size} bytes)."
        )

    try:
        magic, version, stored_checksum, metadata_len = struct.unpack(">4sI32sI", payload[:44])
    except struct.error as e:
        raise SerializationError(f"Failed to unpack header (truncated or malformed payload): {e}.")

    if magic != MAGIC_HEADER:
        raise SerializationError(f"Invalid magic header: expected {MAGIC_HEADER}, got {magic}.")

    if version != FORMAT_VERSION:
        raise SerializationError(
            f"Unsupported serialization version: expected {FORMAT_VERSION}, got {version}."
        )

    header_end = 44
    metadata_end = header_end + metadata_len

    if len(payload) < metadata_end:
        raise SerializationError(
            f"Payload is truncated: metadata length claims {metadata_len} bytes, "
            f"but remaining payload is only {len(payload) - header_end} bytes."
        )

    metadata_bytes = payload[header_end:metadata_end]
    tensor_data_bytes = payload[metadata_end:]

    try:
        metadata_dict = json.loads(metadata_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SerializationError(f"Invalid metadata JSON structure: {e}")

    if not isinstance(metadata_dict, dict) or "tensors" not in metadata_dict:
        raise SerializationError("Invalid metadata schema: missing 'tensors' root key.")
    metadata_version = metadata_dict.get("version")
    if type(metadata_version) is not int or metadata_version != version:
        raise SerializationError("Invalid metadata version: must match the header version.")

    tensors_meta = metadata_dict["tensors"]
    if not isinstance(tensors_meta, list):
        raise SerializationError("Invalid metadata schema: 'tensors' must be a list.")
    if len(tensors_meta) == 0:
        raise SerializationError("Invalid metadata: zero tensors declared in metadata.")

    expected_total_bytes = 0
    for meta in tensors_meta:
        if not isinstance(meta, dict):
            raise SerializationError("Invalid metadata: tensor entry must be a dictionary.")
        length = meta.get("byte_length")
        if type(length) is not int or length < 0:
            raise SerializationError("Invalid tensor byte_length: expected a non-negative integer.")
        expected_total_bytes += length
    if len(tensor_data_bytes) < expected_total_bytes:
        raise SerializationError(
            f"Tensor byte length mismatch: tensor data section has {len(tensor_data_bytes)} bytes, "
            f"but metadata expects {expected_total_bytes} bytes."
        )

    # Check the declared section separately so trailing bytes have a distinct error.
    tensor_data_for_checksum = tensor_data_bytes[:expected_total_bytes]

    hasher = hashlib.sha256()
    hasher.update(struct.pack(">I", metadata_len))
    hasher.update(metadata_bytes)
    hasher.update(tensor_data_for_checksum)
    computed_checksum = hasher.digest()

    if computed_checksum != stored_checksum:
        raise SerializationError(
            "Payload integrity check failed: SHA-256 checksum mismatch "
            "(payload has been corrupted or modified)."
        )

    if len(tensor_data_bytes) > expected_total_bytes:
        raise SerializationError("Unexpected trailing bytes detected after tensor data parsing.")



    state_dict: Dict[str, torch.Tensor] = {}
    offset = 0
    previous_name = None

    for meta in tensors_meta:
        name = meta.get("name")
        dtype_str = meta.get("dtype")
        shape = meta.get("shape")
        byte_length = meta.get("byte_length")

        if not isinstance(name, str) or not name or not isinstance(dtype_str, str):
            raise SerializationError(f"Incomplete tensor metadata entry: {meta}")

        if name == previous_name:
            raise SerializationError(f"Duplicate tensor name in metadata: '{name}'.")
        if previous_name is not None and name < previous_name:
            raise SerializationError("Tensor names must be in lexicographical order.")
        previous_name = name

        if dtype_str not in NAME_TO_DTYPE:
            raise SerializationError(f"Unsupported tensor dtype '{dtype_str}' in metadata for '{name}'.")

        torch_dtype = NAME_TO_DTYPE[dtype_str]
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise SerializationError(f"Invalid tensor shape for '{name}': {shape}")
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        # np.frombuffer(count=...) silently ignores surplus bytes within a tensor.
        if element_count * torch.empty((), dtype=torch_dtype).element_size() != byte_length:
            raise SerializationError(f"Tensor byte length mismatch for '{name}': incompatible shape or dtype.")

        chunk = tensor_data_bytes[offset : offset + byte_length]
        offset += byte_length

        if len(chunk) != byte_length:
            raise SerializationError(f"Truncated tensor buffer for '{name}'.")

        try:
            if torch_dtype == torch.bfloat16:
                values = np.frombuffer(chunk, dtype="<u2", count=element_count).astype(np.uint16, copy=True)
                tensor = torch.from_numpy(values).view(torch.bfloat16).reshape(shape)
            else:
                numpy_dtype = torch.empty((), dtype=torch_dtype).numpy().dtype
                values = np.frombuffer(
                    chunk, dtype=numpy_dtype.newbyteorder("<"), count=element_count
                ).astype(numpy_dtype, copy=True)
                tensor = torch.from_numpy(values).reshape(shape)
        except Exception as e:
            raise SerializationError(f"Failed to reconstruct tensor '{name}' with shape {shape} and dtype {torch_dtype}: {e}")

        state_dict[name] = tensor

    if offset != len(tensor_data_bytes):
        raise SerializationError("Unexpected trailing bytes detected after tensor data parsing.")

    return state_dict
