"""Tests for canonical FEATURE_ORDER, version checks, and CSV/dict order independence."""

import pytest

from src.a2_input_spec.feature_config import FEATURE_ORDER, SCHEMA_VERSION, FeatureDefinition, FeatureSpec
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.schema import (
    ExtraFeaturesError,
    FeatureOrderError,
    MissingFeaturesError,
    align_dataframe_to_feature_order,
    dict_samples_to_dataframe,
    validate_feature_order,
)


def test_feature_order_single_source_integrity():
    assert len(FEATURE_ORDER) == 10
    assert FEATURE_ORDER[0] == "can_id"
    assert FEATURE_ORDER[1] == "dlc"
    assert FEATURE_ORDER[-1] == "data_7"
    assert SCHEMA_VERSION == "0.1.0-mock"


def test_strict_feature_order_accepts_canonical():
    validate_feature_order(FEATURE_ORDER, FEATURE_ORDER, strict_order=True)


def test_strict_feature_order_detects_swapped_order():
    swapped = list(FEATURE_ORDER)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(FeatureOrderError, match="Feature order mismatch"):
        validate_feature_order(swapped, FEATURE_ORDER, strict_order=True)


def test_feature_order_detects_missing_and_extra():
    with pytest.raises(MissingFeaturesError):
        validate_feature_order(FEATURE_ORDER[:-1], FEATURE_ORDER, strict_order=True)
    with pytest.raises(ExtraFeaturesError):
        validate_feature_order(list(FEATURE_ORDER) + ["extra"], FEATURE_ORDER, strict_order=True)


def test_alignment_is_independent_of_csv_column_order():
    df = generate_mock_can_dataset(n_samples=35, seed=10).drop(columns=["label"])
    shuffled_cols = list(reversed(FEATURE_ORDER))
    df_shuffled = df[shuffled_cols].copy()

    aligned = align_dataframe_to_feature_order(df_shuffled, strict_order=False)
    assert tuple(aligned.columns) == FEATURE_ORDER
    assert aligned.equals(df[list(FEATURE_ORDER)])


def test_alignment_is_independent_of_dict_key_order():
    sample_a = {k: i for i, k in enumerate(FEATURE_ORDER)}
    sample_b = {k: i for i, k in reversed(list(enumerate(FEATURE_ORDER)))}
    # Make DLC valid (<=8)
    sample_a["dlc"] = 8
    sample_b["dlc"] = 8

    df_a = dict_samples_to_dataframe([sample_a])
    df_b = dict_samples_to_dataframe([sample_b])
    assert tuple(df_a.columns) == FEATURE_ORDER
    assert tuple(df_b.columns) == FEATURE_ORDER
    assert df_a.equals(df_b)


def test_feature_spec_rejects_label_inside_features():
    with pytest.raises(ValueError, match="must NOT appear in FEATURE_ORDER"):
        FeatureSpec(
            spec_name="BAD",
            schema_version="0.0.1",
            data_status="MOCK",
            feature_definitions=(
                FeatureDefinition(name="can_id", dtype="int", unit="id"),
                FeatureDefinition(name="label", dtype="int", unit="none"),
            ),
        )
