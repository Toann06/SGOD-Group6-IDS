"""Tests for preprocessing pipeline, anti-leakage guarantees, single/batch inference, and artifacts."""

import numpy as np
import pytest

from src.a2_input_spec.feature_config import FEATURE_ORDER, FeatureSpec
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.preprocessing import ArtifactCompatibilityError, IDSPreprocessingPipeline
from src.a2_input_spec.schema import DataLeakageError


def test_end_to_end_multiclass_preprocessing_and_leakage_exclusion():
    df = generate_mock_can_dataset(
        n_samples=300, seed=42, include_leakage_columns=True, inject_missing_count=5
    )
    pipe = IDSPreprocessingPipeline(task_mode="multiclass", scaler_type="standard")
    splits = pipe.fit_transform_split(df, val_size=0.15, test_size=0.15)

    assert splits.rows_dropped_missing == 5
    assert set(splits.validation_report.dropped_leakage_columns) == {
        "timestamp",
        "record_id",
        "source_node",
    }
    assert splits.X_train.shape[1] == len(FEATURE_ORDER)
    assert splits.X_val.shape[1] == len(FEATURE_ORDER)
    assert splits.X_test.shape[1] == len(FEATURE_ORDER)
    assert splits.X_train.dtype == np.float32
    assert splits.y_train.dtype == np.int64
    assert splits.X_train.shape[0] + splits.X_val.shape[0] + splits.X_test.shape[0] == 295


def test_scaler_fitted_only_on_train_split_no_leakage():
    df = generate_mock_can_dataset(n_samples=300, seed=99)
    pipe = IDSPreprocessingPipeline(task_mode="binary", scaler_type="standard")
    splits = pipe.fit_transform_split(df, val_size=0.2, test_size=0.2)

    # X_train should have ~0 mean and ~1 std per feature; X_test uses train's stats (not forced to 0/1)
    train_means = np.abs(splits.X_train.mean(axis=0))
    assert np.all(train_means < 1e-5)
    assert pipe._scaler is not None
    # Verify fitted sample count equals X_train rows only (not full dataset 300)
    assert np.all(np.asarray(pipe._scaler.n_samples_seen_) == splits.X_train.shape[0])


def test_single_and_batch_inference_consistency(tmp_path):
    df = generate_mock_can_dataset(n_samples=200, seed=7)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass", scaler_type="minmax")
    pipe.fit_transform_split(df, val_size=0.15, test_size=0.15)

    art_path = tmp_path / "ids_prep.joblib"
    pipe.save(art_path)
    loaded = IDSPreprocessingPipeline.load(art_path)

    # Take 4 rows, shuffle column order for batch inference
    batch_raw = df[list(reversed(FEATURE_ORDER))].head(4)
    batch_tensor = loaded.transform_batch(batch_raw, strict_order=False)
    assert batch_tensor.shape == (4, len(FEATURE_ORDER))
    assert batch_tensor.dtype == np.float32

    # Single sample from dict (reversed keys) must match row 0 of batch_tensor
    first_dict = {k: int(batch_raw.iloc[0][k]) for k in reversed(FEATURE_ORDER)}
    single_1d = loaded.transform_single(first_dict, squeeze_1d=True)
    single_2d = loaded.transform_single(first_dict, squeeze_1d=False)
    assert single_1d.shape == (len(FEATURE_ORDER),)
    assert single_2d.shape == (1, len(FEATURE_ORDER))
    assert np.allclose(single_1d, batch_tensor[0])
    assert np.allclose(single_2d[0], batch_tensor[0])


def test_inference_rejects_label_leaked_in_input():
    df = generate_mock_can_dataset(n_samples=150, seed=11)
    pipe = IDSPreprocessingPipeline(task_mode="binary")
    pipe.fit_transform_split(df)
    with pytest.raises(DataLeakageError, match="label"):
        pipe.transform_batch(df.head(5))


def test_load_rejects_mismatched_schema_version(tmp_path):
    df = generate_mock_can_dataset(n_samples=150, seed=12)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass")
    pipe.fit_transform_split(df)
    art_path = tmp_path / "ids_v01.joblib"
    pipe.save(art_path)

    different_version_spec = FeatureSpec.from_custom_numeric_columns(
        spec_name="SGOD_CAN_V2",
        schema_version="2.0.0-mismatch",
        feature_names=FEATURE_ORDER,
    )
    with pytest.raises(ArtifactCompatibilityError, match="Schema version mismatch"):
        IDSPreprocessingPipeline.load(art_path, expected_spec=different_version_spec)


def test_load_rejects_mismatched_feature_order_artifact(tmp_path):
    df = generate_mock_can_dataset(n_samples=150, seed=13)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass")
    pipe.fit_transform_split(df)
    art_path = tmp_path / "ids_order.joblib"
    pipe.save(art_path)

    swapped_spec = FeatureSpec.from_custom_numeric_columns(
        spec_name="SGOD_CAN_BUS_IDS_INPUT",
        schema_version=pipe.spec.schema_version,
        feature_names=tuple(reversed(FEATURE_ORDER)),
    )
    with pytest.raises(ArtifactCompatibilityError, match="Feature order mismatch"):
        IDSPreprocessingPipeline.load(art_path, expected_spec=swapped_spec)
