"""Verify C3 weights serialization across model-version changes."""

from pathlib import Path

import pytest
import torch

from models.w05_a2.mlp_model import (
    reorder_state_dict_for_model as reorder_mlp_state_dict,
    verify_checkpoint as verify_mlp_checkpoint,
)
from models.w06_a2.sequence_models import (
    reorder_state_dict_for_model as reorder_sequence_state_dict,
    verify_checkpoint as verify_sequence_checkpoint,
)
from src.federated.serialization import (
    FORMAT_VERSION,
    deserialize_weights,
    serialize_weights,
)


_REPO_ROOT = Path(__file__).resolve().parents[3]
_CHECKPOINTS = [
    pytest.param(
        "w05",
        "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
        "mlp_baseline",
        "1.0.0",
        id="mlp-v1",
    ),
    pytest.param(
        "w06",
        "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
        "cnn1d_seq",
        "2.0.0",
        id="cnn-v2",
    ),
    pytest.param(
        "w06",
        "checkpoints/w06_a2/lstm_b2_baseline_a_23_best.pt",
        "lstm_seq",
        "2.0.0",
        id="lstm-v2",
    ),
]


@pytest.mark.parametrize(
    "family,relative_path,expected_model_id,expected_model_version",
    _CHECKPOINTS,
)
def test_real_model_weights_round_trip_after_architecture_change(
    family: str,
    relative_path: str,
    expected_model_id: str,
    expected_model_version: str,
) -> None:
    checkpoint_path = _REPO_ROOT / relative_path
    if family == "w05":
        model, metadata = verify_mlp_checkpoint(
            checkpoint_path,
            require_frozen=True,
            verify_sha256=True,
        )
        reorder_state_dict = reorder_mlp_state_dict
    else:
        model, metadata = verify_sequence_checkpoint(
            checkpoint_path,
            require_frozen=True,
            verify_sha256=True,
        )
        reorder_state_dict = reorder_sequence_state_dict

    assert metadata["model_id"] == expected_model_id
    assert metadata["model_version"] == expected_model_version
    assert model.compute_model_signature() == metadata["model_signature"]

    original = model.export_canonical_state_dict()
    payload = serialize_weights(original)
    assert int.from_bytes(payload[4:8], byteorder="big") == FORMAT_VERSION

    decoded = deserialize_weights(payload)
    restored = reorder_state_dict(decoded, list(original.keys()))

    assert list(restored.keys()) == list(original.keys())
    assert set(decoded) == set(original)
    for key, tensor in original.items():
        assert restored[key].dtype == tensor.dtype == torch.float32
        assert restored[key].shape == tensor.shape
        assert torch.equal(restored[key], tensor)
