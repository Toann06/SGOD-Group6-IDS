"""Round-trip tests for the FL package transport adapters."""

import torch
import pytest

from src.fl.contracts import ClientUpdatePackage, GlobalWeightsPackage
from src.fl.transport import (
    decode_client_update,
    decode_global_package,
    encode_client_update,
    encode_global_package,
)


def _assert_state_equal(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert actual[name].dtype == tensor.dtype
        assert actual[name].shape == tensor.shape
        assert torch.equal(actual[name], tensor)


def test_global_weights_package_transport_round_trip() -> None:
    state = {"layer.weight": torch.tensor([[1.25, -2.5]], dtype=torch.float32)}
    package = GlobalWeightsPackage(
        task_id="task-1", round_id=2, model_id="ids", model_version="1.0",
        model_signature="signature", global_state_dict=state,
        global_model_hash="hash", local_epochs=1, batch_size=8,
        learning_rate=0.01, sent_at_utc="2026-12-10T00:00:00+00:00",
    )

    envelope = encode_global_package(package)
    recovered = decode_global_package(envelope)

    assert envelope["type"] == "global_weights"
    assert isinstance(envelope["weights"], bytes)
    assert recovered.task_id == package.task_id
    assert recovered.round_id == package.round_id
    assert recovered.model_signature == package.model_signature
    assert recovered.global_model_hash == package.global_model_hash
    assert recovered.sent_at_utc == package.sent_at_utc
    _assert_state_equal(recovered.global_state_dict, state)


def test_client_update_package_transport_round_trip() -> None:
    state = {"layer.bias": torch.tensor([0.5, -0.25], dtype=torch.float32)}
    package = ClientUpdatePackage(
        task_id="task-1", round_id=3, client_id="client-1", update_id="update-1",
        model_id="ids", model_version="1.0", model_signature="signature",
        updated_state_dict=state, num_samples=12, weights_sha256="weights-hash",
        nonce="nonce-1", local_metrics={"loss": 0.25},
        submitted_at_utc="2026-12-10T00:00:00+00:00",
    )

    envelope = encode_client_update(package)
    recovered = decode_client_update(envelope)

    assert envelope["type"] == "client_update"
    assert isinstance(envelope["weights"], bytes)
    assert recovered.task_id == package.task_id
    assert recovered.round_id == package.round_id
    assert recovered.client_id == package.client_id
    assert recovered.update_id == package.update_id
    assert recovered.weights_sha256 == package.weights_sha256
    assert recovered.nonce == package.nonce
    assert recovered.local_metrics == package.local_metrics
    assert recovered.submitted_at_utc == package.submitted_at_utc
    _assert_state_equal(recovered.updated_state_dict, state)


def test_client_update_rejects_non_float32_weights() -> None:
    package = ClientUpdatePackage(
        task_id="task-1", round_id=1, client_id="client-1", update_id="update-1",
        model_id="ids", model_version="1.0", model_signature="signature",
        updated_state_dict={"counter": torch.tensor([1], dtype=torch.int64)},
        num_samples=1, weights_sha256="weights-hash", nonce="nonce-1",
    )

    with pytest.raises(ValueError, match="must use torch.float32"):
        encode_client_update(package)


def test_global_weights_rejects_non_finite_weights() -> None:
    package = GlobalWeightsPackage(
        task_id="task-1", round_id=1, model_id="ids", model_version="1.0",
        model_signature="signature",
        global_state_dict={"weight": torch.tensor([float("nan")])},
        global_model_hash="hash", local_epochs=1, batch_size=8,
        learning_rate=0.01,
    )

    with pytest.raises(ValueError, match="non-finite"):
        encode_global_package(package)
