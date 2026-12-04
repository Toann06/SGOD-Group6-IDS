"""Tests for Binary and Multiclass label mapping."""

import numpy as np
import pytest

from src.a2_input_spec.label_mapping import InvalidLabelError, LabelMapper


def test_binary_label_mapping_valid():
    mapper = LabelMapper.create_default(mode="binary")
    raw = ["Benign", "Normal", "DoS", "Spoofing-GAS", "Spoofing-RPM"]
    y = mapper.transform(raw)
    assert y.dtype == np.int64
    assert y.tolist() == [0, 0, 1, 1, 1]
    assert mapper.num_classes == 2
    assert mapper.inverse_transform([0, 1]) == ("Normal", "Attack")


def test_multiclass_label_mapping_valid():
    mapper = LabelMapper.create_default(mode="multiclass")
    raw = [
        "Benign",
        "DoS",
        "Spoofing-GAS",
        "Spoofing-RPM",
        "Spoofing-SPEED",
        "Spoofing-STEERING_WHEEL",
    ]
    y = mapper.transform(raw)
    assert y.dtype == np.int64
    assert y.tolist() == [0, 1, 2, 3, 4, 5]
    assert mapper.num_classes == 6
    assert mapper.inverse_transform([0, 1, 5]) == ("Benign", "DoS", "Spoofing-STEERING_WHEEL")


def test_invalid_label_raises():
    mapper = LabelMapper.create_default(mode="multiclass")
    with pytest.raises(InvalidLabelError, match="Invalid label"):
        mapper.transform(["Benign", "UnknownAttackType"])


def test_missing_label_raises():
    mapper = LabelMapper.create_default(mode="binary")
    with pytest.raises(InvalidLabelError, match="missing/NaN"):
        mapper.transform(["Benign", None])
