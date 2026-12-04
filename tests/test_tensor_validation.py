"""Tests for tensor shape, dtype, finiteness, and label bounds validation."""

import numpy as np
import pandas as pd
import pytest

from src.a2_input_spec.feature_config import get_feature_spec
from src.a2_input_spec.tensor_validation import (
    TensorValidationError,
    build_causal_3d_sequences,
    validate_feature_tensor,
    validate_label_tensor,
    validate_model_output_contract,
    validate_tensor_pair,
)


def test_valid_1d_and_2d_feature_tensors():
    x_1d = np.zeros((10,), dtype=np.float32)
    x_2d = np.ones((8, 10), dtype=np.float32)
    validate_feature_tensor(x_1d, expected_n_features=10, allow_single_1d=True)
    validate_feature_tensor(x_2d, expected_n_features=10, allow_single_1d=False)


def test_valid_optional_3d_sequence_tensor():
    x_seq = np.zeros((4, 16, 10), dtype=np.float32)
    validate_feature_tensor(
        x_seq,
        expected_n_features=10,
        allow_sequence_3d=True,
        expected_seq_len=16,
    )


def test_wrong_tensor_shape_raises():
    bad_x = np.zeros((8, 9), dtype=np.float32)
    with pytest.raises(TensorValidationError, match="shape mismatch"):
        validate_feature_tensor(bad_x, expected_n_features=10)


def test_3d_tensor_rejected_when_sequence_mode_disabled():
    x_seq = np.zeros((4, 16, 10), dtype=np.float32)
    with pytest.raises(TensorValidationError, match="sequence mode is disabled"):
        validate_feature_tensor(x_seq, expected_n_features=10, allow_sequence_3d=False)


def test_wrong_tensor_dtype_raises():
    bad_dtype = np.zeros((4, 10), dtype=np.float64)
    with pytest.raises(TensorValidationError, match="dtype mismatch"):
        validate_feature_tensor(bad_dtype, expected_n_features=10)


def test_nan_in_tensor_raises():
    x = np.zeros((4, 10), dtype=np.float32)
    x[1, 3] = np.nan
    with pytest.raises(TensorValidationError, match="NaN or \\+/-Inf"):
        validate_feature_tensor(x, expected_n_features=10)


def test_label_tensor_out_of_bounds_raises():
    x = np.zeros((4, 10), dtype=np.float32)
    y = np.array([0, 1, 2, 6], dtype=np.int64)  # num_classes=6 -> max valid index is 5
    with pytest.raises(TensorValidationError, match="out of bounds"):
        validate_tensor_pair(x, y, expected_n_features=10, num_classes=6)


def test_batch_size_mismatch_raises():
    x = np.zeros((4, 10), dtype=np.float32)
    y = np.array([0, 1, 2], dtype=np.int64)
    with pytest.raises(TensorValidationError, match="Batch size mismatch"):
        validate_tensor_pair(x, y, expected_n_features=10, num_classes=6)


@pytest.mark.parametrize(
    "profile,expected_dim",
    [
        ("mock_10", 10),
        ("hcrl_frame_18", 18),
        ("b2_baseline_b_22", 22),
        ("b2_baseline_a_23", 23),
    ],
)
def test_dynamic_feature_dimensions_not_hardcoded_to_10(profile, expected_dim):
    spec = get_feature_spec(profile)
    assert spec.n_features == expected_dim
    x = np.zeros((5, expected_dim), dtype=np.float32)
    y = np.array([0, 1, 0, 1, 0], dtype=np.int64)
    validate_tensor_pair(x, y, expected_n_features=spec.n_features, num_classes=2)
    with pytest.raises(TensorValidationError, match="shape mismatch"):
        validate_tensor_pair(x, y, expected_n_features=expected_dim + 1, num_classes=2)


def test_causal_3d_sequence_respects_boundaries_and_resets():
    # 6 frames: first 3 in train (source A), next 3 in val (source A or gap > 1s)
    # With seq_len=3, ONLY window [0,1,2] and [3,4,5] are valid; NO window crosses boundary!
    x = np.arange(6 * 18, dtype=np.float32).reshape(6, 18)
    y = np.array([0, 0, 1, 0, 1, 0], dtype=np.int64)
    meta = pd.DataFrame(
        {
            "source_file": ["DoS_dataset.csv"] * 6,
            "split": ["train", "train", "train", "val", "val", "val"],
            "segment_id": [0, 0, 0, 0, 0, 0],
            "timestamp": [10.0, 10.01, 10.02, 20.0, 20.01, 20.02],
        }
    )
    x_3d, y_seq = build_causal_3d_sequences(x, y, seq_len=3, num_classes=2, metadata_df=meta)
    assert x_3d.shape == (2, 3, 18)
    assert x_3d.dtype == np.float32
    assert list(y_seq) == [1, 0]

    # Test gap boundary inside same split & segment blocks cross-gap sequence
    meta_gap = meta.copy()
    meta_gap["split"] = "train"
    meta_gap.loc[3:, "timestamp"] = [12.5, 12.51, 12.52]  # gap = 2.48s > 1.0s
    x_3d_gap, _ = build_causal_3d_sequences(
        x, y, seq_len=3, num_classes=2, metadata_df=meta_gap, gap_seconds=1.0
    )
    assert x_3d_gap.shape == (2, 3, 18)


def test_model_output_contract_binary_and_multiclass():
    y_bin = np.array([0, 1, 0, 1], dtype=np.int64)
    validate_model_output_contract(np.zeros((4, 1), dtype=np.float32), y_bin, "binary", 2)
    validate_model_output_contract(np.zeros((4, 2), dtype=np.float32), y_bin, "binary", 2)
    with pytest.raises(TensorValidationError):
        validate_model_output_contract(np.zeros((4, 5), dtype=np.float32), y_bin, "binary", 2)

    y_mc = np.array([0, 1, 2, 4], dtype=np.int64)
    validate_model_output_contract(np.zeros((4, 5), dtype=np.float32), y_mc, "multiclass", 5)
    with pytest.raises(TensorValidationError, match="shape mismatch"):
        validate_model_output_contract(np.zeros((4, 4), dtype=np.float32), y_mc, "multiclass", 5)
