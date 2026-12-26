"""W7-C1: SGOD v1 bytes, G4 adapter/framing and C2 acceptance without training."""

import base64
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct

import pytest
import torch

from models.w04_a2 import compute_state_dict_sha256 as server_hash
from models.w05_a2.mlp_model import compute_state_dict_sha256 as client_hash
from models.w05_a2.mlp_model import reorder_state_dict_for_model
from src.federated.serialization import SerializationError, deserialize_weights, serialize_weights
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.fl.socket_transport import DEFAULT_MAX_FRAME_BYTES, receive_envelope, send_envelope
from src.fl.transport import (
    decode_client_update,
    decode_global_package,
    encode_client_update,
    encode_global_package,
)
from src.integration.fl_e2e_bridge import build_g4_update_package, transport_and_submit_g4


ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-26T00:00:00+00:00"


@pytest.fixture
def update():
    # Reversed insertion order and a transposed view exercise both canonicalizations.
    state = {
        "fc.weight": torch.tensor([[1.0, 3.0], [2.0, 4.0]], dtype=torch.float32).T,
        "fc.bias": torch.tensor([-0.0, -2.5], dtype=torch.float32),
    }
    return ClientUpdatePackage(
        task_id="w7-c1", round_id=3, client_id="c1", update_id="u3",
        model_id="fixture", model_version="1.0", model_signature="a" * 64,
        updated_state_dict=state, num_samples=7, weights_sha256=client_hash(state),
        nonce="nonce-3", local_metrics={"train_loss": 0.125, "train_duration_ms": 1.5},
        submitted_at_utc=STAMP,
    )


def read_metadata(payload):
    size = int.from_bytes(payload[40:44], "big")
    return json.loads(payload[44:44 + size])


def replace_metadata(payload, metadata):
    """Keep the original tensor section and a valid checksum to isolate schema errors."""
    original_size = int.from_bytes(payload[40:44], "big")
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    body = struct.pack(">I", len(encoded)) + encoded + payload[44 + original_size:]
    return payload[:8] + sha256(body).digest() + body


def assert_same_state(actual, expected):
    assert list(actual) == list(expected)
    for name, ref in expected.items():
        tensor = actual[name]
        assert tensor.device.type == "cpu" and tensor.is_contiguous()
        assert tensor.dtype == ref.dtype == torch.float32
        assert tensor.shape == ref.shape
        assert torch.equal(tensor, ref)
        assert tensor.numpy().tobytes() == ref.numpy().tobytes(order="C")


class TestSerializationUnit:
    @pytest.mark.parametrize("name", ["", 1])
    def test_encoder_rejects_invalid_names_before_sorting(self, name):
        with pytest.raises(SerializationError, match="names"):
            serialize_weights({"valid": torch.ones(1), name: torch.ones(1)})

    def test_v1_golden_bytes_and_two_hash_domains(self, update):
        state = update.updated_state_dict
        payload = serialize_weights(state)
        assert payload == serialize_weights(state) == serialize_weights(dict(reversed(state.items())))
        metadata = (
            b'{"tensors":[{"byte_length":8,"dtype":"float32","name":"fc.bias","shape":[2]},'
            b'{"byte_length":16,"dtype":"float32","name":"fc.weight","shape":[2,2]}],"version":1}'
        )
        bias = struct.pack("<2f", -0.0, -2.5)
        weight = struct.pack("<4f", 1, 2, 3, 4)
        body = struct.pack(">I", len(metadata)) + metadata + bias + weight
        assert len(payload) == 44 + len(metadata) + 24
        assert payload == b"SGOD\x00\x00\x00\x01" + sha256(body).digest() + body
        canonical = (
            b"sgod-torch-bin-v1|fc.bias|1|(2,)|float32|" + bias
            + b"fc.weight|2|(2, 2)|float32|" + weight
        )
        restored = deserialize_weights(payload)
        assert_same_state(restored, dict(sorted(state.items())))
        assert update.weights_sha256 == server_hash(restored) == sha256(canonical).hexdigest()
        assert update.weights_sha256 not in {payload[8:40].hex(), sha256(payload).hexdigest()}

    @pytest.mark.parametrize(("change", "reason"), [
        ("empty", "truncated"), ("short_header", "truncated"), ("short_json", "truncated"),
        ("short_tensor", "Tensor byte length mismatch"), ("magic", "Invalid magic"),
        ("version", "Unsupported serialization version"), ("trailing", "trailing bytes"),
        ("checksum", "checksum mismatch"), ("metadata", "checksum mismatch"),
        ("tensor", "checksum mismatch"),
    ])
    def test_corruption_at_g4_decode(self, update, change, reason):
        envelope = encode_client_update(update)
        raw = envelope["weights"]
        damaged = {
            "empty": b"", "short_header": raw[:43], "short_json": raw[:45],
            "short_tensor": raw[:-1], "magic": b"BAD!" + raw[4:],
            "version": raw[:4] + struct.pack(">I", 2) + raw[8:],
            "trailing": raw + b"\x00", "checksum": raw[:8] + bytes([raw[8] ^ 1]) + raw[9:],
            "metadata": raw.replace(b"fc.bias", b"fc.biaz"),
            "tensor": raw[:-1] + bytes([raw[-1] ^ 1]),
        }[change]
        with pytest.raises(SerializationError, match=reason):
            decode_client_update({**envelope, "weights": damaged})

    @pytest.mark.parametrize(("field", "value"), [
        ("name", None), ("name", ["bias"]), ("dtype", "complex64"), ("dtype", []),
        ("shape", [1]), ("shape", [True, 2]), ("shape", 2), ("shape", [-1]),
        ("byte_length", "8"), ("byte_length", -1), ("byte_length", None),
    ])
    def test_invalid_entry_with_valid_checksum(self, update, field, value):
        raw = serialize_weights(update.updated_state_dict)
        meta = read_metadata(raw)
        meta["tensors"][0][field] = value
        with pytest.raises(SerializationError) as error:
            deserialize_weights(replace_metadata(raw, meta))
        assert "checksum mismatch" not in str(error.value)

    @pytest.mark.parametrize("case", [
        "missing_version", "wrong_version", "bool_version", "missing_length",
        "non_object", "duplicate_name", "unordered",
    ])
    def test_malformed_manifest_with_valid_checksum(self, update, case):
        raw = serialize_weights(update.updated_state_dict)
        meta = read_metadata(raw)
        entries = meta["tensors"]
        if case == "missing_version":
            del meta["version"]
        elif case == "wrong_version":
            meta["version"] = 2
        elif case == "bool_version":
            meta["version"] = True
        elif case == "missing_length":
            del entries[0]["byte_length"]
        elif case == "non_object":
            entries[0] = None
        elif case == "duplicate_name":
            entries[1]["name"] = entries[0]["name"]
        else:
            entries[0]["name"] = "z.bias"
        with pytest.raises(SerializationError) as error:
            deserialize_weights(replace_metadata(raw, meta))
        assert "checksum mismatch" not in str(error.value)


class FragmentedStream(BytesIO):
    """Socket test double delivering at most three bytes per recv call."""

    def sendall(self, data):
        self.write(data)

    def recv(self, count):
        return self.read(min(count, 3))


class TestG4Contract:
    def test_frame_boundary_and_all_metadata(self, update):
        envelope = encode_client_update(update)
        stream = FragmentedStream()
        send_envelope(stream, envelope)
        frame = stream.getvalue()
        size = int.from_bytes(frame[:4], "big")
        assert size == len(frame) - 4
        body = json.loads(frame[4:])
        assert base64.b64decode(body.pop("weights"), validate=True) == serialize_weights(update.updated_state_dict)
        expected = vars(update).copy()
        state = expected.pop("updated_state_dict")
        assert body == {"type": "client_update", **expected}
        send_envelope(stream, envelope, max_frame_bytes=size)
        stream.seek(0)
        for _ in range(2):
            received = receive_envelope(stream, max_frame_bytes=size)
            assert received == envelope
            decoded = decode_client_update(received)
            decoded_fields = vars(decoded).copy()
            decoded_fields.pop("updated_state_dict")
            assert decoded_fields == expected
            assert_same_state(decoded.updated_state_dict, dict(sorted(state.items())))
        assert stream.read() == b""

    def test_size_limit_before_send_or_body_read(self, update):
        assert DEFAULT_MAX_FRAME_BYTES == 64 * 1024 * 1024
        stream = FragmentedStream()
        with pytest.raises(ValueError, match="exceeds maximum"):
            send_envelope(stream, encode_client_update(update), max_frame_bytes=16)
        assert stream.getvalue() == b""
        for size in (0, DEFAULT_MAX_FRAME_BYTES + 1):
            with pytest.raises(ValueError, match="Invalid envelope frame size"):
                receive_envelope(FragmentedStream(struct.pack(">I", size)))

    @pytest.mark.parametrize("body", [b"{", b'{"weights":"!"}', b'{"type":"client_update"}'])
    def test_bad_json_or_base64(self, body):
        with pytest.raises(ValueError, match="JSON|base64"):
            receive_envelope(FragmentedStream(struct.pack(">I", len(body)) + body))

    @pytest.mark.parametrize("cut", [2, -1])
    def test_incomplete_frame(self, update, cut):
        stream = FragmentedStream()
        send_envelope(stream, encode_client_update(update))
        with pytest.raises(EOFError, match="complete envelope"):
            receive_envelope(FragmentedStream(stream.getvalue()[:cut]))

    @pytest.mark.parametrize("key", ["model_signature", "weights_sha256", "nonce", "weights"])
    def test_missing_g4_field(self, update, key):
        envelope = encode_client_update(update)
        del envelope[key]
        with pytest.raises(KeyError) as error:
            decode_client_update(envelope)
        assert error.value.args == (key,)

    def test_wrong_direction(self, update):
        envelope = encode_client_update(update)
        with pytest.raises(ValueError, match="client_update"):
            decode_client_update({**envelope, "type": "global_weights"})

    @pytest.mark.parametrize(("value", "dtype", "reason"), [
        (float("nan"), torch.float32, "non-finite"),
        (float("inf"), torch.float32, "non-finite"),
        (-float("inf"), torch.float32, "non-finite"),
        (1.0, torch.float64, "float32"), (1, torch.int32, "float32"),
    ])
    def test_adapter_rejects_even_with_valid_binary_checksum(self, update, value, dtype, reason):
        bad = {"fc.bias": torch.full((2,), value, dtype=dtype)}
        with pytest.raises(ValueError, match=reason):
            encode_client_update(replace(update, updated_state_dict=bad))
        envelope = encode_client_update(update)
        envelope["weights"] = serialize_weights(bad)
        with pytest.raises(ValueError, match=reason):
            decode_client_update(envelope)


@pytest.fixture
def server():
    # FLServer verifies the frozen sidecar and loads weights_only on CPU.
    checkpoint = ROOT / "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"
    return FLServer(task_id="w7-c1", checkpoint_path=checkpoint)


@pytest.fixture
def cnn_update(server):
    g3 = server.create_global_package()
    g3.sent_at_utc = STAMP
    received = decode_global_package(encode_global_package(g3))
    keys = server.checkpoint_meta["state_dict_keys"]
    state = reorder_state_dict_for_model(received.global_state_dict, keys)
    assert_same_state(state, server.global_state)
    assert client_hash(state) == received.global_model_hash == server.checkpoint_meta["state_dict_sha256"]
    # A fixed local delta distinguishes the update from the original global model.
    state["classifier.bias"] = state["classifier.bias"] + 0.125
    package = build_g4_update_package(
        received, "client-01", state, 7, {"train_loss": 0.25, "train_duration_ms": 2.0},
        nonce="fixed-w7",
    )
    return replace(package, submitted_at_utc=STAMP)


class TestClientServerIntegration:
    def test_bridge_restores_registration_order_before_submit(self, server, cnn_update):
        keys = server.checkpoint_meta["state_dict_keys"]
        raw = encode_client_update(cnn_update)
        decoded = decode_client_update(raw)
        assert list(decoded.updated_state_dict) == sorted(keys) != keys
        assert server_hash(decoded.updated_state_dict) == cnn_update.weights_sha256
        assert server.submit_update(decoded) is False
        assert server.rejected_updates[-1]["reason"] == "STATE_DICT_KEYS_MISMATCH"
        assert not server.validator.accepted_clients

        accepted, size = transport_and_submit_g4(server, cnn_update, keys)
        assert accepted and size == len(raw["weights"])
        (stored,) = server.accepted_updates
        assert_same_state(stored.updated_state_dict, cnn_update.updated_state_dict)
        assert encode_client_update(stored) == raw
        assert stored.weights_sha256 == server_hash(stored.updated_state_dict) != server.global_model_hash
        assert server.global_model_hash == server.checkpoint_meta["state_dict_sha256"]

    @pytest.mark.parametrize(("field", "value", "reason"), [
        ("task_id", "other", "TASK_ID_MISMATCH"),
        ("round_id", True, "ROUND_ID_MISMATCH"),
        ("model_id", "other", "MODEL_ID_MISMATCH"),
        ("model_version", "99", "MODEL_VERSION_MISMATCH"),
        ("model_signature", "0" * 64, "MODEL_SIGNATURE_MISMATCH"),
        ("nonce", "", "INVALID_NONCE"),
        ("num_samples", 0, "INVALID_NUM_SAMPLES"),
        ("weights_sha256", "0" * 64, "WEIGHTS_HASH_MISMATCH"),
    ])
    def test_server_rejects_wrong_envelope_metadata(self, server, cnn_update, field, value, reason):
        bad = replace(cnn_update, **{field: value})
        accepted, _ = transport_and_submit_g4(server, bad, list(server.global_state))
        assert not accepted
        assert server.rejected_updates == [{"client_id": cnn_update.client_id, "reason": reason}]
        assert not server.accepted_updates and not server.validator.accepted_clients
        assert server.global_model_hash == server.checkpoint_meta["state_dict_sha256"]

    @pytest.mark.parametrize("case", ["wrong_shape", "changed_value", "swapped_buffers"])
    def test_valid_binary_checksum_still_requires_model_validation(self, server, cnn_update, case):
        state = cnn_update.updated_state_dict.copy()
        reason = "WEIGHTS_HASH_MISMATCH"
        if case == "wrong_shape":
            state["classifier.bias"] = state["classifier.bias"].reshape(1, -1)
            reason = "TENSOR_SHAPE_MISMATCH:classifier.bias"
        elif case == "changed_value":
            state["classifier.bias"] = state["classifier.bias"] + 1
        else:
            left, right = "backbone.0.bias", "backbone.1.weight"
            assert state[left].shape == state[right].shape and not torch.equal(state[left], state[right])
            state[left], state[right] = state[right], state[left]
        bad = replace(cnn_update, updated_state_dict=state)
        if case == "wrong_shape":
            bad.weights_sha256 = client_hash(state)
        keys = list(server.global_state)
        accepted, _ = transport_and_submit_g4(server, bad, keys)
        assert not accepted and server.rejected_updates[-1]["reason"] == reason
        assert not server.accepted_updates and not server.validator.accepted_clients
        assert server.global_model_hash == server.checkpoint_meta["state_dict_sha256"]
        assert transport_and_submit_g4(server, cnn_update, keys)[0] is True
        assert_same_state(server.accepted_updates[0].updated_state_dict, cnn_update.updated_state_dict)
