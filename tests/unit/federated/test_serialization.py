"""
Unit tests for deterministic PyTorch weights serialization and deserialization.
"""

import struct
import json
import hashlib
import pytest
import torch

from src.federated.serialization import (
    serialize_weights,
    deserialize_weights,
    SerializationError,
    MAGIC_HEADER,
    FORMAT_VERSION,
)


def test_valid_round_trip_and_values():
    """1, 4, 5, 6, 7: Valid round-trip preserving dtypes, shapes, and values across multiple tensors."""
    sd = {
        "fc.weight": torch.tensor([[1.5, -2.0], [3.1, 4.2]], dtype=torch.float32),
        "fc.bias": torch.tensor([0.1, -0.1], dtype=torch.float32),
    }
    payload = serialize_weights(sd)
    recovered = deserialize_weights(payload)

    assert set(recovered.keys()) == set(sd.keys())
    for k in sd:
        assert recovered[k].dtype == sd[k].dtype
        assert recovered[k].shape == sd[k].shape
        assert torch.equal(recovered[k], sd[k])


def test_deterministic_serialization():
    """2: Identical weights serialized twice produce identical bytes."""
    sd = {
        "layer1.weight": torch.randn(4, 4, dtype=torch.float32),
        "layer1.bias": torch.zeros(4, dtype=torch.float32),
    }
    b1 = serialize_weights(sd)
    b2 = serialize_weights(sd)
    assert b1 == b2


def test_key_insertion_order_independence():
    """3: Different dictionary insertion orders produce identical bytes."""
    t1 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    t2 = torch.tensor([3.0, 4.0], dtype=torch.float32)

    sd_order1 = {"b_layer": t2, "a_layer": t1}
    sd_order2 = {"a_layer": t1, "b_layer": t2}

    b1 = serialize_weights(sd_order1)
    b2 = serialize_weights(sd_order2)

    assert b1 == b2


def test_scalar_tensor():
    """8: Scalar tensor serialization and deserialization."""
    sd = {"scalar_param": torch.tensor(3.14159, dtype=torch.float32)}
    payload = serialize_weights(sd)
    recovered = deserialize_weights(payload)

    assert recovered["scalar_param"].shape == torch.Size([])
    assert recovered["scalar_param"].item() == pytest.approx(3.14159)


def test_zero_sized_tensor():
    """9: Zero-sized tensor serialization and deserialization."""
    sd = {"empty_tensor": torch.empty((0, 5), dtype=torch.float32)}
    payload = serialize_weights(sd)
    recovered = deserialize_weights(payload)

    assert recovered["empty_tensor"].shape == torch.Size([0, 5])
    assert recovered["empty_tensor"].numel() == 0


def test_empty_state_dict_rejection():
    """10: Empty state_dict rejection."""
    with pytest.raises(SerializationError, match="empty"):
        serialize_weights({})


def test_invalid_input_type():
    """11: Invalid input type."""
    with pytest.raises(SerializationError, match="must be a dictionary"):
        serialize_weights(["not", "a", "dict"])  # type: ignore

    with pytest.raises(SerializationError, match="Payload must be bytes"):
        deserialize_weights("not_bytes")  # type: ignore


def test_unsupported_dtype():
    """12: Unsupported dtype rejection."""
    sd = {"complex_tensor": torch.tensor([1.0 + 2.0j], dtype=torch.complex64)}
    with pytest.raises(SerializationError, match="Unsupported tensor dtype"):
        serialize_weights(sd)


def test_unsupported_serialization_version():
    """13: Unsupported serialization version rejection."""
    sd = {"w": torch.tensor([1.0, 2.0])}
    payload = serialize_weights(sd)
    payload_list = bytearray(payload)
    struct.pack_into(">I", payload_list, 4, 99)

    with pytest.raises(SerializationError, match="Unsupported serialization version"):
        deserialize_weights(bytes(payload_list))


def test_invalid_magic_header():
    """14: Invalid magic header rejection."""
    sd = {"w": torch.tensor([1.0, 2.0])}
    payload = serialize_weights(sd)
    payload_list = bytearray(payload)
    payload_list[0:4] = b"BADH"

    with pytest.raises(SerializationError, match="Invalid magic header"):
        deserialize_weights(bytes(payload_list))


def test_truncated_payload():
    """15: Truncated payload rejection."""
    sd = {"w": torch.tensor([1.0, 2.0])}
    payload = serialize_weights(sd)
    with pytest.raises(SerializationError, match="truncated"):
        deserialize_weights(payload[:20])



def test_modified_payload_checksum_mismatch():
    """16: Modified payload / checksum mismatch detection."""
    sd = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}
    payload = serialize_weights(sd)
    payload_list = bytearray(payload)
    payload_list[-1] ^= 0xFF

    with pytest.raises(SerializationError, match="checksum mismatch"):
        deserialize_weights(bytes(payload_list))


def test_unexpected_trailing_bytes():
    """17: Unexpected trailing bytes rejection."""
    sd = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}
    payload = serialize_weights(sd)

    # To test unexpected trailing bytes where checksum is valid over the expected payload,
    # but extra bytes are appended beyond expected_total_bytes:
    # In serialize_weights, checksum is computed over metadata + entire tensor_data_bytes.
    # If we append trailing bytes to a valid payload, the deserializer computes checksum over tensor_data_for_checksum (which is tensor_data_bytes[:expected_total_bytes]).
    # Since tensor_data_for_checksum matches the original tensor data bytes, the computed checksum matches stored_checksum!
    # Then, the check `if len(tensor_data_bytes) > expected_total_bytes` catches the trailing bytes and raises "Unexpected trailing bytes detected".
    # Wait, why did test_unexpected_trailing_bytes fail with checksum mismatch earlier?
    # Because in our test code we did:
    # hasher.update(tensor_data_bytes_with_trailing)
    # which hashed the extra bytes into the new checksum!
    # If we hash only `tensor_data_bytes_only` for the new checksum, then stored_checksum matches tensor_data_for_checksum, AND len(tensor_data_bytes) > expected_total_bytes!

    magic, version, stored_checksum, metadata_len = struct.unpack(">4sI32sI", payload[:44])
    metadata_bytes = payload[44 : 44 + metadata_len]
    tensor_data_bytes_only = payload[44 + metadata_len :]

    tensor_data_bytes_with_trailing = tensor_data_bytes_only + b"EXTRA_BYTES"

    hasher = hashlib.sha256()
    hasher.update(struct.pack(">I", metadata_len))
    hasher.update(metadata_bytes)
    hasher.update(tensor_data_bytes_only)  # Hash only the valid part so checksum matches!
    new_checksum = hasher.digest()

    new_header = struct.pack(">4sI32sI", MAGIC_HEADER, FORMAT_VERSION, new_checksum, metadata_len)
    bad_payload = new_header + metadata_bytes + tensor_data_bytes_with_trailing

    with pytest.raises(SerializationError, match="Unexpected trailing bytes"):
        deserialize_weights(bad_payload)






def test_invalid_metadata_structure():
    """18: Invalid metadata missing 'tensors' key."""
    sd = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}
    payload = serialize_weights(sd)

    _, version, stored_checksum, metadata_len = struct.unpack(">4sI32sI", payload[:44])
    bad_meta_json = json.dumps({"version": 1, "invalid_key": []}, sort_keys=True).encode("utf-8")
    new_metadata_len = len(bad_meta_json)
    tensor_data_bytes = payload[44 + metadata_len:]

    hasher = hashlib.sha256()
    hasher.update(struct.pack(">I", new_metadata_len))
    hasher.update(bad_meta_json)
    hasher.update(tensor_data_bytes)
    new_checksum = hasher.digest()

    new_header = struct.pack(">4sI32sI", MAGIC_HEADER, FORMAT_VERSION, new_checksum, new_metadata_len)
    bad_payload = new_header + bad_meta_json + tensor_data_bytes

    with pytest.raises(SerializationError, match="missing 'tensors' root key"):
        deserialize_weights(bad_payload)


def test_tensor_byte_length_mismatch():
    """19: Tensor byte-length mismatch detection."""
    sd = {"w": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)}
    payload = serialize_weights(sd)

    magic, version, stored_checksum, metadata_len = struct.unpack(">4sI32sI", payload[:44])
    metadata_bytes = payload[44 : 44 + metadata_len]
    tensor_data_bytes = payload[44 + metadata_len :]

    meta_dict = json.loads(metadata_bytes.decode("utf-8"))
    meta_dict["tensors"][0]["byte_length"] = 999

    new_meta_bytes = json.dumps(meta_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    new_metadata_len = len(new_meta_bytes)

    hasher = hashlib.sha256()
    hasher.update(struct.pack(">I", new_metadata_len))
    hasher.update(new_meta_bytes)
    hasher.update(tensor_data_bytes)
    new_checksum = hasher.digest()

    new_header = struct.pack(">4sI32sI", MAGIC_HEADER, FORMAT_VERSION, new_checksum, new_metadata_len)
    bad_payload = new_header + new_meta_bytes + tensor_data_bytes

    with pytest.raises(SerializationError, match="Tensor byte length mismatch"):
        deserialize_weights(bad_payload)
