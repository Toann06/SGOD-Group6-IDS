"""Tests for schema, data type, range, missing values, empty dataset, and leakage validation."""

import numpy as np
import pandas as pd
import pytest

from src.a2_input_spec.feature_config import FEATURE_ORDER, get_default_feature_spec
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.schema import (
    DataLeakageError,
    ExtraFeaturesError,
    InvalidDtypeError,
    InvalidValueRangeError,
    MissingFeaturesError,
    MissingValuesError,
    SchemaValidationError,
    assert_no_label_or_leakage_in_features,
    validate_dataframe_schema,
)


def test_valid_schema_passes():
    df = generate_mock_can_dataset(n_samples=60, seed=1)
    report = validate_dataframe_schema(df, require_label=True, strict_feature_order=True)
    assert report.row_count == 60
    assert report.feature_columns == FEATURE_ORDER
    assert report.missing_value_rows == 0


def test_empty_dataset_raises():
    df = pd.DataFrame(columns=list(FEATURE_ORDER) + ["label"])
    with pytest.raises(SchemaValidationError, match="empty"):
        validate_dataframe_schema(df, require_label=True)


def test_missing_feature_raises():
    df = generate_mock_can_dataset(n_samples=40, seed=2).drop(columns=["data_4"])
    with pytest.raises(MissingFeaturesError, match="data_4"):
        validate_dataframe_schema(df, require_label=True)


def test_extra_feature_raises():
    df = generate_mock_can_dataset(n_samples=40, seed=3)
    df["unexpected_col"] = 1
    with pytest.raises(ExtraFeaturesError, match="unexpected_col"):
        validate_dataframe_schema(df, require_label=True, allow_extra_columns=False)


def test_invalid_dtype_string_in_numeric_raises():
    df = generate_mock_can_dataset(n_samples=40, seed=4)
    df["data_0"] = df["data_0"].astype(object)
    df.loc[0, "data_0"] = "corrupted_str"
    with pytest.raises(InvalidDtypeError, match="non-numeric"):
        validate_dataframe_schema(df, require_label=True)


def test_invalid_dtype_fractional_in_int_raises():
    df = generate_mock_can_dataset(n_samples=40, seed=5)
    df["dlc"] = df["dlc"].astype(float)
    df.loc[0, "dlc"] = 3.5
    with pytest.raises(InvalidDtypeError, match="integer"):
        validate_dataframe_schema(df, require_label=True)


def test_missing_values_disallowed_raises():
    df = generate_mock_can_dataset(n_samples=40, seed=6, inject_missing_count=3)
    with pytest.raises(MissingValuesError, match="missing values"):
        validate_dataframe_schema(df, require_label=True, allow_missing_values=False)


def test_out_of_range_value_raises():
    df = generate_mock_can_dataset(n_samples=40, seed=7)
    df.loc[0, "dlc"] = 9  # CAN DLC max is 8
    with pytest.raises(InvalidValueRangeError, match="dlc"):
        validate_dataframe_schema(df, require_label=True)


def test_label_in_inference_features_raises_leakage():
    df = generate_mock_can_dataset(n_samples=40, seed=8)
    with pytest.raises(DataLeakageError, match="label"):
        validate_dataframe_schema(df, require_label=False)


def test_leakage_column_in_feature_list_raises():
    spec = get_default_feature_spec()
    with pytest.raises(DataLeakageError, match="timestamp"):
        assert_no_label_or_leakage_in_features(["can_id", "timestamp"], spec=spec)
