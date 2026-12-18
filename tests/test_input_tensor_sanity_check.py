"""Tests for SGOD A2 Input Tensor Sanity Check (Groups A-E: Valid, Invalid, Boundary, Sequence, Reproducibility)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.a2_input_spec.adapter import adapt_normalized_to_features
from src.a2_input_spec.feature_config import FEATURE_ORDER, FeatureSpec, get_default_feature_spec, get_feature_spec
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.preprocessing import (
    ArtifactCompatibilityError,
    IDSPreprocessingPipeline,
    purged_temporal_split,
    run_integrated_v1_pipeline,
)
from src.a2_input_spec.sanity_check import (
    _make_synthetic_b1_stream,
    compute_array_sha256,
    evaluate_tensor_sanity,
    run_full_sanity_check_suite,
    run_reproducibility_check,
    verify_external_tensor_source,
    verify_feature_order_integrity,
    verify_purge_gap_coverage,
    verify_saved_npz_artifact,
)
from src.a2_input_spec.schema import (
    DataLeakageError,
    ExtraFeaturesError,
    FeatureOrderError,
    InvalidDtypeError,
    MissingFeaturesError,
    SchemaValidationError,
)
from src.a2_input_spec.tensor_validation import (
    TensorValidationError,
    build_causal_3d_sequences,
    validate_feature_tensor,
)


# =====================================================================
# GROUP A — VALID INPUT
# =====================================================================


def test_group_a_valid_mock_pipeline_multiclass_and_binary():
    df = generate_mock_can_dataset(
        n_samples=300, seed=42, include_leakage_columns=True, inject_missing_count=3
    )
    spec = get_default_feature_spec()

    for mode, n_cls in (("multiclass", 6), ("binary", 2)):
        pipe = IDSPreprocessingPipeline(spec=spec, task_mode=mode, random_state=42)
        splits = pipe.fit_transform_split(df)
        assert splits.rows_dropped_missing == 3  # 3 intentional mock missing rows dropped
        for X_sp, y_sp in (
            (splits.X_train, splits.y_train),
            (splits.X_val, splits.y_val),
            (splits.X_test, splits.y_test),
        ):
            checks = evaluate_tensor_sanity(
                X_sp,
                y_sp,
                expected_spec=spec,
                num_classes=n_cls,
                expected_batch_size=len(y_sp),
                check_prefix=f"VALID_{mode.upper()}",
                data_origin="MOCK DATA",
                require_non_constant=True,
            )
            assert all(c.status == "PASS" for c in checks)


def test_group_a_valid_schema_v1_profiles_and_causal_3d():
    synth = _make_synthetic_b1_stream(n_per_source=30)
    for prof, mode in (
        ("hcrl_frame_18", "multiclass"),
        ("b2_baseline_a_23", "binary"),
        ("b2_baseline_b_22", "binary"),
    ):
        res = run_integrated_v1_pipeline(
            synth,
            feature_profile=prof,  # type: ignore[arg-type]
            task_mode=mode,  # type: ignore[arg-type]
            payload_encoding="hex",
            random_state=42,
        )
        checks = evaluate_tensor_sanity(
            res.X_train,
            res.y_train,
            expected_spec=res.pipeline.spec,
            num_classes=res.pipeline.label_mapper.num_classes,
            expected_batch_size=len(res.y_train),
            check_prefix=f"V1_{prof}",
            data_origin="SYNTHETIC_B1_B2",
        )
        assert all(c.status == "PASS" for c in checks)

    res_b2b = run_integrated_v1_pipeline(
        synth, feature_profile="b2_baseline_b_22", task_mode="binary", payload_encoding="hex"
    )
    X_3d, y_3d = build_causal_3d_sequences(res_b2b.X_train, res_b2b.y_train, seq_len=4, num_classes=2)
    checks_3d = evaluate_tensor_sanity(
        X_3d,
        y_3d,
        expected_spec=res_b2b.pipeline.spec,
        num_classes=2,
        expected_batch_size=len(y_3d),
        allow_sequence_3d=True,
        expected_seq_len=4,
        data_origin="SYNTHETIC_B1_B2",
    )
    assert all(c.status == "PASS" for c in checks_3d)


def test_group_a_full_sanity_suite_writes_artifacts_and_logs(tmp_path):
    art_dir = tmp_path / "artifacts"
    log_dir = tmp_path / "logs"
    report = run_full_sanity_check_suite(
        real_data_dir=tmp_path / "absent_real_data",
        save_artifacts_dir=art_dir,
        save_logs_dir=log_dir,
        seed=42,
    )
    assert report.overall_status == "PASS"
    assert report.exit_code == 0
    assert report.counts["FAIL"] == 0
    assert report.counts["SKIP"] >= 1  # Real raw HCRL check must SKIP, never PASS

    assert (log_dir / "sanity_check_summary.json").is_file()
    assert (log_dir / "sanity_check_run.log").is_file()
    summary = json.loads((log_dir / "sanity_check_summary.json").read_text(encoding="utf-8"))
    assert summary["overall_status"] == "PASS"

    # All saved versioned .npz bundles + metadata must verify cleanly on reload
    for fname, prof in (
        ("mock_0_1_0_multiclass_tensors.npz", "mock_10"),
        ("schema_v1_synthetic_b2_baseline_b_22_tensors.npz", "b2_baseline_b_22"),
    ):
        npz_rep = verify_saved_npz_artifact(art_dir / fname, expected_profile=prof)
        assert npz_rep.overall_status == "PASS" and npz_rep.exit_code == 0

    b1_fix_npz = art_dir / "b1_fixture_12rows_hcrl_frame_18_tensors.npz"
    if b1_fix_npz.is_file():
        fix_rep = verify_saved_npz_artifact(b1_fix_npz, expected_profile="hcrl_frame_18")
        assert fix_rep.overall_status == "PASS" and fix_rep.exit_code == 0


# =====================================================================
# GROUP B — INVALID INPUT
# =====================================================================


def test_group_b_invalid_feature_schema_columns_order_and_dtype():
    df = generate_mock_can_dataset(n_samples=150, seed=42, include_leakage_columns=True)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass")
    pipe.fit_transform_split(df)
    inf_df = df.drop(columns=["label", "timestamp", "record_id", "source_node"]).dropna().head(6)

    with pytest.raises(MissingFeaturesError):
        pipe.transform_batch(inf_df.drop(columns=["data_4"]))

    extra_df = inf_df.copy()
    extra_df["extra_feature"] = 0
    with pytest.raises(ExtraFeaturesError):
        pipe.transform_batch(extra_df)

    swapped_cols = list(reversed(list(inf_df.columns)))
    with pytest.raises(FeatureOrderError):
        pipe.transform_batch(inf_df[swapped_cols], strict_order=True)

    bad_dtype_df = inf_df.copy()
    bad_dtype_df["can_id"] = bad_dtype_df["can_id"].astype(object)
    bad_dtype_df.iloc[0, bad_dtype_df.columns.get_loc("can_id")] = "non_numeric_id"
    with pytest.raises(InvalidDtypeError):
        pipe.transform_batch(bad_dtype_df)


def test_group_b_invalid_tensors_nan_inf_empty_shape_dtype_labels():
    spec = get_default_feature_spec()
    X_ok = np.ones((8, 10), dtype=np.float32)
    y_ok = np.zeros((8,), dtype=np.int64)

    # NaN
    X_nan = X_ok.copy()
    X_nan[2, 3] = np.nan
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_nan, y_ok, expected_spec=spec, num_classes=2))

    # +Inf and -Inf
    X_pinf = X_ok.copy()
    X_pinf[0, 0] = np.inf
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_pinf, y_ok, expected_spec=spec, num_classes=2))
    X_ninf = X_ok.copy()
    X_ninf[1, 5] = -np.inf
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_ninf, y_ok, expected_spec=spec, num_classes=2))

    # Empty tensor
    X_empty = np.empty((0, 10), dtype=np.float32)
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_empty, expected_spec=spec))

    # Wrong shape (missing feature col) & rank 4D & batch size mismatch
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_ok[:, :9], expected_spec=spec))
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(np.ones((1, 2, 2, 10), dtype=np.float32), expected_spec=spec))
    assert any(
        c.status == "FAIL"
        for c in evaluate_tensor_sanity(X_ok, expected_spec=spec, expected_batch_size=99)
    )

    # Wrong dtypes & out-of-bounds y
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_ok.astype(np.float64), y_ok, expected_spec=spec, num_classes=2))
    assert any(c.status == "FAIL" for c in evaluate_tensor_sanity(X_ok, y_ok.astype(np.int32), expected_spec=spec, num_classes=2))
    assert any(
        c.status == "FAIL"
        for c in evaluate_tensor_sanity(X_ok, np.full((8,), 5, dtype=np.int64), expected_spec=spec, num_classes=2)
    )


def test_group_b_invalid_sample_count_3d_mode_leakage_and_artifact(tmp_path):
    df = generate_mock_can_dataset(n_samples=150, seed=42, include_leakage_columns=True)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass")
    pipe.fit_transform_split(df)
    art_path = tmp_path / "mock_pipe.joblib"
    pipe.save(art_path)

    # Multi-row batch sent to transform_single
    inf_df = df.drop(columns=["label", "timestamp", "record_id", "source_node"]).dropna()
    with pytest.raises(ValueError, match="1 row"):
        pipe.transform_single(inf_df.head(3))

    # 3D tensor when sequence mode disabled
    X_3d = np.ones((2, 4, 10), dtype=np.float32)
    checks = evaluate_tensor_sanity(X_3d, expected_spec=pipe.spec, allow_sequence_3d=False)
    assert any(c.status == "FAIL" for c in checks)

    # Incompatible schema version
    v2_spec = FeatureSpec.from_custom_numeric_columns(
        spec_name="SGOD_CAN_BUS_IDS_INPUT",
        schema_version="2.0.0-mismatch",
        feature_names=FEATURE_ORDER,
    )
    with pytest.raises(ArtifactCompatibilityError, match="Schema version mismatch"):
        IDSPreprocessingPipeline.load(art_path, expected_spec=v2_spec)

    # Leaked label in inference
    with pytest.raises(DataLeakageError, match="label"):
        pipe.transform_batch(df.dropna().head(4))


# =====================================================================
# GROUP C — BOUNDARY CASES
# =====================================================================


def test_group_c_single_sample_and_small_and_large_batches():
    df_small = generate_mock_can_dataset(n_samples=200, seed=42, include_leakage_columns=True)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass", random_state=42)
    pipe.fit_transform_split(df_small)

    clean = df_small.drop(columns=["label", "timestamp", "record_id", "source_node"]).dropna()
    # Single sample 1D and 2D
    X_1d = pipe.transform_single(clean.iloc[0].to_dict(), squeeze_1d=True)
    X_2d = pipe.transform_single(clean.iloc[[0]], squeeze_1d=False)
    assert all(
        c.status == "PASS"
        for c in evaluate_tensor_sanity(
            X_1d, expected_spec=pipe.spec, expected_batch_size=1, allow_single_1d=True
        )
    )
    assert all(
        c.status == "PASS"
        for c in evaluate_tensor_sanity(X_2d, expected_spec=pipe.spec, expected_batch_size=1)
    )

    # Small batch (2 rows)
    X_b2 = pipe.transform_batch(clean.head(2))
    assert all(
        c.status == "PASS"
        for c in evaluate_tensor_sanity(X_b2, expected_spec=pipe.spec, expected_batch_size=2)
    )

    # Larger batch (5000 mock samples end-to-end)
    df_large = generate_mock_can_dataset(n_samples=5000, seed=42)
    splits_large = pipe.fit_transform_split(df_large)
    total_large = splits_large.X_train.shape[0] + splits_large.X_val.shape[0] + splits_large.X_test.shape[0]
    assert total_large == len(df_large) - splits_large.rows_dropped_missing
    assert all(
        c.status == "PASS"
        for c in evaluate_tensor_sanity(
            splits_large.X_train,
            splits_large.y_train,
            expected_spec=pipe.spec,
            num_classes=6,
            expected_batch_size=len(splits_large.y_train),
        )
    )


def test_group_c_schema_domain_extremes_and_empty_after_filter():
    # Extreme CAN boundaries in Schema 1.0.0: id=0, id=2047 (11-bit max), id=0x1FFFFFFF (29-bit max), dlc=0 & dlc=8, bytes 0x00 & 0xFF
    df_ext = pd.DataFrame(
        [
            {"can_id": "0000", "dlc": 0, **{f"data_{i}": "" for i in range(8)}},
            {"can_id": "07ff", "dlc": 8, **{f"data_{i}": "00" for i in range(8)}},
            {"can_id": "1fffffff", "dlc": 8, **{f"data_{i}": "ff" for i in range(8)}},
        ]
    )
    batch, _ = adapt_normalized_to_features(df_ext, include_can_id=True, include_temporal=False, payload_encoding="hex")
    spec18 = get_feature_spec("hcrl_frame_18")
    X_raw_18 = batch.features_df[list(spec18.feature_order)].to_numpy(dtype=np.float32)
    checks_18 = evaluate_tensor_sanity(X_raw_18, expected_spec=spec18, expected_batch_size=3, data_origin="SYNTHETIC_B1_B2")
    assert all(c.status == "PASS" for c in checks_18)
    assert X_raw_18[1, 0] == 2047.0 and X_raw_18[2, 0] == float(0x1FFFFFFF)

    # All rows dropped after missing filter -> pipeline must raise instead of emitting (0, 10) empty tensor
    df_all_nan = generate_mock_can_dataset(n_samples=30, seed=7)
    df_all_nan["data_0"] = np.nan
    pipe = IDSPreprocessingPipeline(task_mode="multiclass", missing_strategy="drop")
    with pytest.raises((ValueError, SchemaValidationError)):
        pipe.fit_transform_split(df_all_nan)


def test_group_c_constant_collapse_detection_and_cli_exit_code(tmp_path):
    spec = get_default_feature_spec()
    X_collapsed = np.zeros((10, 10), dtype=np.float32)
    checks = evaluate_tensor_sanity(X_collapsed, expected_spec=spec, require_non_constant=True)
    assert any(c.check_id.endswith("NON_COLLAPSED") and c.status == "FAIL" for c in checks)

    # Verify CLI script runs independently and returns exit code 0 while preserving real-data SKIP
    script = Path(__file__).resolve().parents[1] / "examples" / "sanity_check_input_tensor.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--artifacts-dir",
            str(tmp_path / "cli_art"),
            "--real-data-dir",
            str(tmp_path / "no_raw"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "[SKIP]" in proc.stdout
    assert "Overall      : PASS" in proc.stdout


def _create_valid_npz_bundle(tmp_path: Path) -> Path:
    spec = get_default_feature_spec()
    X_train = np.arange(80, dtype=np.float32).reshape(8, 10)
    y_train = np.array([0, 1, 2, 3, 4, 5, 0, 1], dtype=np.int64)
    npz_path = tmp_path / "bundle.npz"
    meta_path = tmp_path / "bundle.meta.json"
    np.savez(npz_path, X_train=X_train, y_train=y_train)
    meta_path.write_text(
        json.dumps(
            {
                "artifact_version": "1.1.1-sanity",
                "schema_version": spec.schema_version,
                "feature_profile": "mock_10",
                "data_origin": "MOCK DATA",
                "feature_order": list(spec.feature_order),
                "n_features": spec.n_features,
                "num_classes": 6,
                "shapes": {"X_train": [8, 10], "y_train": [8]},
                "dtypes": {"X_train": "float32", "y_train": "int64"},
                "array_sha256": {
                    "X_train": compute_array_sha256(X_train),
                    "y_train": compute_array_sha256(y_train),
                },
            }
        ),
        encoding="utf-8",
    )
    return npz_path


def test_group_b_artifact_corruption_metadata_order_and_tampering(tmp_path):
    # Missing file
    with pytest.raises(FileNotFoundError):
        verify_saved_npz_artifact(tmp_path / "does_not_exist.npz", expected_profile="mock_10")

    # Corrupt NPZ archive bytes -> FAIL report (exit_code == 1), never crash/PASS
    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE")
    corrupt_rep = verify_saved_npz_artifact(corrupt_npz, expected_profile="mock_10", require_metadata=False)
    assert corrupt_rep.overall_status == "FAIL" and corrupt_rep.exit_code == 1

    # NPZ missing X keys -> FAIL
    no_x_npz = tmp_path / "no_x.npz"
    np.savez(no_x_npz, aux_only=np.ones((2, 2), dtype=np.float32))
    no_x_rep = verify_saved_npz_artifact(no_x_npz, expected_profile="mock_10", require_metadata=False)
    assert no_x_rep.overall_status == "FAIL"

    # Base valid bundle for targeted metadata/tamper fault injection
    npz_path = _create_valid_npz_bundle(tmp_path)
    meta_path = npz_path.with_suffix(".meta.json")
    orig_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Swapped feature_order with SAME n_features=10 -> must FAIL
    swapped_meta = dict(orig_meta)
    swapped_order = list(orig_meta["feature_order"])
    swapped_order[2], swapped_order[3] = swapped_order[3], swapped_order[2]
    swapped_meta["feature_order"] = swapped_order
    meta_path.write_text(json.dumps(swapped_meta), encoding="utf-8")
    assert verify_saved_npz_artifact(npz_path, expected_profile="mock_10").overall_status == "FAIL"

    # Schema mismatch, invalid data_origin, shape/dtype mismatch, invalid num_classes & missing metadata key
    for bad_patch in (
        {"schema_version": "9.9.9"},
        {"data_origin": "UNKNOWN_UNTRUSTED"},
        {"shapes": {"X_train": [99, 10], "y_train": [99]}},
        {"dtypes": {"X_train": "float64", "y_train": "int64"}},
        {"num_classes": "bad_value"},
        {"num_classes": 2},  # Actual y_train contains classes [0..5]
        {"array_keys": ["X_train", "y_train", "X_val"]},  # X_val declared in meta but absent from NPZ
    ):
        patched = {**orig_meta, **bad_patch}
        meta_path.write_text(json.dumps(patched), encoding="utf-8")
        assert verify_saved_npz_artifact(npz_path, expected_profile="mock_10").overall_status == "FAIL"

    # Non-numeric ndarray triggers clean FAIL / TensorValidationError (no ufunc 'isfinite' TypeError)
    str_arr = np.array([["a"] * 10, ["b"] * 10])
    str_checks = evaluate_tensor_sanity(str_arr, expected_spec=get_default_feature_spec())
    assert any(c.status == "FAIL" for c in str_checks)
    with pytest.raises(TensorValidationError, match="numeric"):
        validate_feature_tensor(str_arr, expected_n_features=10, expected_dtype=str_arr.dtype)

    # Corrupt sidecar JSON
    meta_path.write_text("{corrupt json", encoding="utf-8")
    assert verify_saved_npz_artifact(npz_path, expected_profile="mock_10").overall_status == "FAIL"

    # Missing sidecar JSON when require_metadata=True
    meta_path.unlink()
    assert verify_saved_npz_artifact(npz_path, expected_profile="mock_10", require_metadata=True).overall_status == "FAIL"

    # Post-creation tampering of tensor bytes AND out-of-bounds tampered label (caught by SHA-256 + num_classes)
    meta_path.write_text(json.dumps(orig_meta), encoding="utf-8")
    tampered_x = np.arange(80, dtype=np.float32).reshape(8, 10)
    tampered_x[0, 0] = 999.0
    tampered_y = np.array([0, 1, 2, 3, 4, 99, 0, 1], dtype=np.int64)
    np.savez(npz_path, X_train=tampered_x, y_train=tampered_y)
    tamper_rep = verify_saved_npz_artifact(npz_path, expected_profile="mock_10")
    assert tamper_rep.overall_status == "FAIL"
    failed_ids = {it.check_id for it in tamper_rep.items if it.status == "FAIL"}
    assert "NPZ_SHA256_X_TRAIN" in failed_ids
    assert "NPZ_X_TRAIN_LABEL_PAIR" in failed_ids

    # Missing paired y_train key
    np.savez(npz_path, X_train=np.ones((8, 10), dtype=np.float32))
    assert verify_saved_npz_artifact(npz_path, expected_profile="mock_10").overall_status == "FAIL"


def test_group_c_indivisible_batch_3d_boundaries_and_profiles():
    # Non-divisible batch count (103 rows) preserves sample total without dropping remainder
    df_103 = generate_mock_can_dataset(n_samples=103, seed=11)
    pipe = IDSPreprocessingPipeline(task_mode="multiclass", random_state=11)
    sp_103 = pipe.fit_transform_split(df_103)
    assert sp_103.X_train.shape[0] + sp_103.X_val.shape[0] + sp_103.X_test.shape[0] == 103

    # Minimum 3D sequence: exactly seq_len rows -> 1 valid sequence; seq_len - 1 -> raises
    spec = get_feature_spec("hcrl_frame_18")
    X_min = np.ones((4, 18), dtype=np.float32)
    y_min = np.array([0, 1, 0, 1], dtype=np.int64)
    X_seq1, y_seq1 = build_causal_3d_sequences(X_min, y_min, seq_len=4, num_classes=2)
    assert X_seq1.shape == (1, 4, 18) and list(y_seq1) == [1]

    with pytest.raises(TensorValidationError, match="No valid causal 3D sequences"):
        build_causal_3d_sequences(X_min[:3], y_min[:3], seq_len=4, num_classes=2)

    # Sequence missing expected timestep (len=3 instead of 4) fails evaluate_tensor_sanity
    bad_seq_checks = evaluate_tensor_sanity(
        np.ones((2, 3, 18), dtype=np.float32),
        expected_spec=spec,
        allow_sequence_3d=True,
        expected_seq_len=4,
    )
    assert any(c.status == "FAIL" for c in bad_seq_checks)

    # Canonical Feature Order integrity across all 4 profiles (10, 18, 22, 23)
    for prof_name, exp_dim in (
        ("mock_10", 10),
        ("hcrl_frame_18", 18),
        ("b2_baseline_b_22", 22),
        ("b2_baseline_a_23", 23),
    ):
        prof_spec = get_feature_spec(prof_name)  # type: ignore[arg-type]
        assert prof_spec.n_features == exp_dim
        chk = verify_feature_order_integrity(prof_spec, profile_name=prof_name)  # type: ignore[arg-type]
        assert chk.status == "PASS"


# =====================================================================
# GROUP D — SEQUENCE 3D INTEGRITY
# =====================================================================


def test_group_d_causal_3d_sequence_boundaries_and_determinism():
    # Reject missing boundary metadata when require_boundary_metadata=True
    X = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.int64)
    with pytest.raises(TensorValidationError, match="Boundary metadata_df"):
        build_causal_3d_sequences(X, y, seq_len=3, num_classes=2, require_boundary_metadata=True)

    # Session boundary & backward timestamp prevent future/cross-session contamination
    meta = pd.DataFrame(
        {
            "source_file": ["DoS_dataset.csv"] * 8,
            "split": ["train"] * 8,
            "session_id": ["s1", "s1", "s1", "s1", "s2", "s2", "s2", "s2"],
            # Row 2->3 jumps backward (10.02 -> 9.50) breaking s1 run; s2 starts at row 4
            "timestamp": [10.00, 10.01, 10.02, 9.50, 20.00, 20.01, 20.02, 20.03],
        }
    )
    X_3d, y_3d = build_causal_3d_sequences(
        X, y, seq_len=3, num_classes=2, metadata_df=meta, require_boundary_metadata=True
    )
    # Valid runs: [0,1,2] (row 3 discarded as isolated backward point) and [4,5,6], [5,6,7] -> 3 sequences
    assert X_3d.shape == (3, 3, 4)
    assert np.array_equal(X_3d[0], X[0:3]) and y_3d[0] == y[2]
    assert np.array_equal(X_3d[1], X[4:7]) and y_3d[1] == y[6]
    assert np.array_equal(X_3d[2], X[5:8]) and y_3d[2] == y[7]

    # Negative boundary tests across split, segment_id, flow_id, group_id, client_id & gap > gap_seconds
    for boundary_col, vals in (
        ("split", ["train"] * 3 + ["val"] * 5),
        ("segment_id", [0, 0, 0, 1, 1, 1, 1, 1]),
        ("flow_id", ["f1"] * 3 + ["f2"] * 5),
        ("group_id", ["g1"] * 3 + ["g2"] * 5),
        ("client_id", ["c1"] * 3 + ["c2"] * 5),
    ):
        b_meta = pd.DataFrame(
            {
                boundary_col: vals,
                "timestamp": [10.00 + 0.01 * k for k in range(8)],
            }
        )
        # First block has 3 rows -> 1 seq ([0,1,2]); second block has 5 rows -> 3 seqs ([3..5],[4..6],[5..7]);
        # windows [1..3] and [2..4] spanning boundary must NEVER appear
        Xb, yb = build_causal_3d_sequences(
            X, y, seq_len=3, num_classes=2, metadata_df=b_meta, require_boundary_metadata=True
        )
        assert Xb.shape == (4, 3, 4)
        for w in Xb:
            assert not np.array_equal(w, X[1:4])
            assert not np.array_equal(w, X[2:5])

    gap_meta = pd.DataFrame({"timestamp": [10.00, 10.01, 10.02, 12.00, 12.01, 12.02, 12.03, 12.04]})
    Xg, yg = build_causal_3d_sequences(
        X, y, seq_len=3, num_classes=2, metadata_df=gap_meta, gap_seconds=1.0, require_boundary_metadata=True
    )
    assert Xg.shape == (4, 3, 4)

    # Integrated pipeline exposes train_meta: derive expected count analytically from source groups
    synth = _make_synthetic_b1_stream(n_per_source=36)
    res_b2b = run_integrated_v1_pipeline(
        synth,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        payload_encoding="hex",
        random_state=42,
    )
    assert res_b2b.train_meta is not None and len(res_b2b.train_meta) == len(res_b2b.X_train)
    seq_len = 4
    X_seq_a, y_seq_a = build_causal_3d_sequences(
        res_b2b.X_train,
        res_b2b.y_train,
        seq_len=seq_len,
        num_classes=2,
        metadata_df=res_b2b.train_meta,
        require_boundary_metadata=True,
    )
    X_seq_unguarded, _ = build_causal_3d_sequences(
        res_b2b.X_train,
        res_b2b.y_train,
        seq_len=seq_len,
        num_classes=2,
        metadata_df=None,
    )
    # Analytically verify 3 * (25 - 4 + 1) = 66 vs 72 unguarded (6 cross-source windows blocked)
    src_counts = [int((res_b2b.train_meta["source_file"] == s).sum()) for s in res_b2b.train_meta["source_file"].unique()]
    expected_bounded = sum(max(0, n - seq_len + 1) for n in src_counts)
    assert len(X_seq_a) == expected_bounded
    assert len(X_seq_unguarded) - len(X_seq_a) == (len(src_counts) - 1) * (seq_len - 1)

    # Verify every emitted window has strictly monotonic non-decreasing timestamps and homogeneous source_file
    expected_windows_idx = []
    srcs = res_b2b.train_meta["source_file"].tolist()
    for i in range(len(res_b2b.X_train) - seq_len + 1):
        if len(set(srcs[i : i + seq_len])) == 1:
            expected_windows_idx.append(i)
    assert len(expected_windows_idx) == len(X_seq_a)
    for out_k, start_row in enumerate(expected_windows_idx):
        assert np.array_equal(X_seq_a[out_k], res_b2b.X_train[start_row : start_row + seq_len])
        assert y_seq_a[out_k] == res_b2b.y_train[start_row + seq_len - 1]

    X_seq_b, y_seq_b = build_causal_3d_sequences(
        res_b2b.X_train,
        res_b2b.y_train,
        seq_len=seq_len,
        num_classes=2,
        metadata_df=res_b2b.train_meta,
        require_boundary_metadata=True,
    )
    assert np.array_equal(X_seq_a, X_seq_b) and np.array_equal(y_seq_a, y_seq_b)


# =====================================================================
# GROUP E — REPRODUCIBILITY, ANTI-LEAKAGE PROOF & CLI HYGIENE
# =====================================================================


def test_group_e_reproducibility_and_train_only_anti_leakage_proof(tmp_path):
    repro = run_reproducibility_check(real_data_dir=tmp_path / "absent", seed=42)
    assert repro["reproducible"] is True
    assert repro["counts_match"] is True
    assert repro["check_ids_and_statuses_match"] is True
    assert repro["tensor_summaries_and_sha256_match"] is True

    # Perturbing validation/test frames must NOT change train scaler or X_train
    synth = _make_synthetic_b1_stream(n_per_source=36)
    base_res = run_integrated_v1_pipeline(
        synth,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        payload_encoding="hex",
        random_state=42,
    )
    perturbed = synth.copy()
    # Corrupt tail rows belonging to test split (>= last 25% of each source)
    for src in perturbed["source_file"].unique():
        idx = perturbed.index[perturbed["source_file"] == src]
        perturbed.loc[idx[-8:], "data_0"] = "ff"
    pert_res = run_integrated_v1_pipeline(
        perturbed,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        payload_encoding="hex",
        random_state=42,
    )
    assert np.array_equal(base_res.X_train, pert_res.X_train)
    assert np.allclose(base_res.pipeline._scaler.mean_, pert_res.pipeline._scaler.mean_)  # type: ignore[union-attr]
    assert np.allclose(base_res.pipeline._scaler.scale_, pert_res.pipeline._scaler.scale_)  # type: ignore[union-attr]

    # 0.1.0-mock scaler train-only guarantee & normalized inference leakage rejection
    df_mock = generate_mock_can_dataset(n_samples=120, seed=42, include_leakage_columns=True, inject_missing_count=2)
    pipe_mock = IDSPreprocessingPipeline(task_mode="multiclass", missing_strategy="drop", random_state=42)
    sp_mock = pipe_mock.fit_transform_split(df_mock)
    assert int(np.asarray(pipe_mock._scaler.n_samples_seen_).min()) == sp_mock.X_train.shape[0]  # type: ignore[union-attr]

    # Normalized inference must block leaked label/flag_raw/attack_type
    with pytest.raises(DataLeakageError):
        base_res.pipeline.transform_normalized_batch(synth.head(5), payload_encoding="hex")


def test_group_e_cli_help_errors_and_cwd_independence(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "sanity_check_input_tensor.py"

    # --help
    p_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
    assert p_help.returncode == 0
    assert "--verify-npz" in p_help.stdout

    # Invalid profile
    p_prof = subprocess.run(
        [sys.executable, str(script), "--profile", "nonexistent_profile"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_prof.returncode != 0

    # Nonexistent --verify-npz path fails cleanly without traceback
    p_miss = subprocess.run(
        [sys.executable, str(script), "--verify-npz", str(tmp_path / "missing.npz")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_miss.returncode == 1
    assert "NPZ_VERIFY_INPUT_ERROR" in p_miss.stderr

    # Negative --seed fails cleanly
    p_seed = subprocess.run(
        [sys.executable, str(script), "--seed", "-1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_seed.returncode == 1

    # CWD independence: execute from tmp_path instead of repo root
    p_cwd = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output-dir",
            str(tmp_path / "cwd_out"),
            "--artifacts-dir",
            str(tmp_path / "cwd_art"),
            "--real-data-dir",
            str(tmp_path / "no_raw"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cwd.returncode == 0
    assert (tmp_path / "cwd_art" / "mock_0_1_0_multiclass_tensors.npz").is_file()
    assert (tmp_path / "cwd_out" / "sanity_check_summary.json").is_file()


def test_group_d_inp05_purge_gap_exceeds_causal_windows():
    # Realistic HCRL-scale stream (span=200s -> 1% purge gap ~2.0s > max(1.0s, rolling, seq))
    df_long = pd.DataFrame(
        {
            "timestamp": np.concatenate(
                [np.linspace(1478198000.0, 1478198200.0, 120), np.linspace(1478199000.0, 1478199200.0, 120)]
            ),
            "source_file": ["DoS_dataset.csv"] * 120 + ["Fuzzy_dataset.csv"] * 120,
        }
    )
    sp_long = purged_temporal_split(df_long, gap_frac=0.01, shared_tail_policy="exclude")
    chk_pass = verify_purge_gap_coverage(df_long, sp_long, gap_seconds=1.0, iat_window=10, seq_len=4)
    assert chk_pass.status == "PASS"

    # Short stream (span=10s -> 1% purge gap ~0.1s <= 1.0s window) must report FAIL
    df_short = pd.DataFrame(
        {"timestamp": np.linspace(1478198000.0, 1478198010.0, 100), "source_file": ["DoS_dataset.csv"] * 100}
    )
    sp_short = purged_temporal_split(df_short, gap_frac=0.01, shared_tail_policy="exclude")
    chk_fail = verify_purge_gap_coverage(df_short, sp_short, gap_seconds=1.0, iat_window=10, seq_len=4)
    assert chk_fail.status == "FAIL"


def test_group_b_group_c_external_c1_c2_ir07_nan_inf_detection(tmp_path):
    spec = get_feature_spec("b2_baseline_b_22")
    cols = list(spec.feature_order)
    X_ok = np.arange(80 * len(cols), dtype=np.float32).reshape(80, len(cols))
    y_ok = np.array([i % 2 for i in range(80)], dtype=np.int64)
    ok_csv = tmp_path / "c2_valid_output.csv"
    df_ok = pd.DataFrame(X_ok, columns=cols)
    df_ok["label"] = y_ok
    df_ok.to_csv(ok_csv, index=False)

    rep_ok = verify_external_tensor_source(ok_csv, expected_profile="b2_baseline_b_22")
    assert rep_ok.overall_status == "PASS" and rep_ok.exit_code == 0

    # Inject 72 NaN/Inf anomalies simulating Group C (C2 Week-2 IR-07) alert
    df_bad = df_ok.copy()
    for r in range(36):
        df_bad.iloc[r, 0] = np.nan
        df_bad.iloc[r, 1] = np.inf
    bad_csv = tmp_path / "c2_ir07_72_nan_inf.csv"
    df_bad.to_csv(bad_csv, index=False)

    rep_bad = verify_external_tensor_source(bad_csv, expected_profile="b2_baseline_b_22")
    assert rep_bad.overall_status == "FAIL" and rep_bad.exit_code == 1
    finite_items = [it for it in rep_bad.items if it.check_id.endswith("_FINITE")]
    assert len(finite_items) == 1
    assert finite_items[0].metrics["nan_count"] == 36
    assert finite_items[0].metrics["posinf_count"] == 36

    # BUG-03 regression: injected out-of-bounds fake label y=999 MUST FAIL (never max(y)+1)
    df_fake_y = df_ok.copy()
    df_fake_y.loc[0, "label"] = 999
    fake_y_csv = tmp_path / "c2_fake_y_999.csv"
    df_fake_y.to_csv(fake_y_csv, index=False)
    rep_fake_y = verify_external_tensor_source(fake_y_csv, expected_profile="b2_baseline_b_22")
    assert rep_fake_y.overall_status == "FAIL" and rep_fake_y.exit_code == 1

    # BUG-04a regression: valid external C2 .npz WITHOUT .meta.json PASSES; tampered label fails
    c2_npz = tmp_path / "c2_no_meta.npz"
    np.savez(
        c2_npz,
        X_train=X_ok[:40],
        y_train=y_ok[:40],
        X_val=X_ok[40:60],
        y_val=y_ok[40:60],
        X_test=X_ok[60:],
        y_test=y_ok[60:],
        X_seq_3d=np.ones((4, 4, len(cols)), dtype=np.float32),
        y_seq_3d=np.array([0, 1, 0, 1], dtype=np.int64),
    )
    rep_npz_ok = verify_external_tensor_source(c2_npz, expected_profile="b2_baseline_b_22")
    assert rep_npz_ok.overall_status == "PASS" and rep_npz_ok.exit_code == 0

    y_bad_npz = y_ok[:40].copy()
    y_bad_npz[0] = 999
    c2_npz_bad = tmp_path / "c2_no_meta_bad_label.npz"
    np.savez(c2_npz_bad, X_train=X_ok[:40], y_train=y_bad_npz)
    assert verify_external_tensor_source(c2_npz_bad, expected_profile="b2_baseline_b_22").overall_status == "FAIL"

    # BUG-04b & BUG-05 regression: bundled G1 normalized fixture works standalone
    bundled_b1 = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "b1_preprocess_fixture"
    dos_norm_csv = bundled_b1 / "DoS_dataset.csv.normalized.csv"
    assert dos_norm_csv.is_file()
    rep_g1 = verify_external_tensor_source(dos_norm_csv)  # auto-selects hcrl_frame_18 for G1
    assert rep_g1.overall_status == "PASS" and rep_g1.exit_code == 0

    # Auto-detect G2 18-col feature CSV when --profile is omitted
    spec18 = get_feature_spec("hcrl_frame_18")
    g2_18_csv = tmp_path / "c2_frame18_auto.csv"
    df_18 = pd.DataFrame(np.arange(12 * 18, dtype=np.float32).reshape(12, 18), columns=list(spec18.feature_order))
    df_18["label"] = [i % 2 for i in range(12)]
    df_18.to_csv(g2_18_csv, index=False)
    rep_g2_18 = verify_external_tensor_source(g2_18_csv)
    assert rep_g2_18.overall_status == "PASS" and rep_g2_18.exit_code == 0

    standalone_art = tmp_path / "standalone_art"
    rep_standalone = run_full_sanity_check_suite(
        b1_fixture_dir=bundled_b1,
        real_data_dir=tmp_path / "no_raw",
        save_artifacts_dir=standalone_art,
        save_logs_dir=tmp_path / "standalone_logs",
    )
    assert rep_standalone.overall_status == "PASS"
    assert (standalone_art / "b1_fixture_12rows_hcrl_frame_18_tensors.npz").is_file()


def test_group_c_auto_detect_profiles_23_22_18_10_and_g1_disambiguation(tmp_path):
    # 1) Pure 10 feature columns (no G1 metadata) must auto-detect as mock_10
    mock_cols = list(get_feature_spec("mock_10").feature_order)
    mock_csv = tmp_path / "pure_mock_10.csv"
    df_mock10 = pd.DataFrame(
        np.arange(12 * 10, dtype=np.float32).reshape(12, 10),
        columns=mock_cols,
    )
    df_mock10["label"] = [i % 6 for i in range(12)]
    df_mock10.to_csv(mock_csv, index=False)

    rep_mock10 = verify_external_tensor_source(mock_csv)
    assert rep_mock10.overall_status == "PASS" and rep_mock10.exit_code == 0
    fo_mock = [it for it in rep_mock10.items if it.check_id == "EXT_FEATURE_ORDER_INTEGRITY"]
    assert len(fo_mock) == 1 and fo_mock[0].metrics["profile"] == "mock_10"

    # Explicit --profile mock_10 remains consistent
    rep_mock10_explicit = verify_external_tensor_source(mock_csv, expected_profile="mock_10")
    assert rep_mock10_explicit.overall_status == "PASS"

    # 2) Same 10 CAN columns + valid G1 metadata markers must auto-detect as G1 (hcrl_frame_18)
    g1_rows = []
    for i in range(6):
        row = {
            "timestamp": f"{1478198000.0 + i * 0.01:.6f}",
            "can_id": "0316",
            "dlc": "4",
            "data_0": "00",
            "data_1": "08",
            "data_2": "fe",
            "data_3": "10",
            **{f"data_{k}": "" for k in range(4, 8)},
            "flag_raw": "T" if i == 0 else "R",
            "label": "1" if i == 0 else "0",
            "attack_type": "dos" if i == 0 else "normal",
            "source_file": "DoS_dataset.csv",
            "source_line": str(i + 1),
        }
        g1_rows.append(row)
    g1_csv = tmp_path / "g1_with_meta.csv"
    pd.DataFrame(g1_rows).to_csv(g1_csv, index=False)

    rep_g1 = verify_external_tensor_source(g1_csv)
    assert rep_g1.overall_status == "PASS" and rep_g1.exit_code == 0
    fo_g1 = [it for it in rep_g1.items if it.check_id == "EXT_FEATURE_ORDER_INTEGRITY"]
    assert len(fo_g1) == 1 and fo_g1[0].metrics["profile"] == "hcrl_frame_18"
    assert any(it.check_id == "EXT_INPUT_STAGE" and "G1" in it.description for it in rep_g1.items)

    # Explicit --profile hcrl_frame_18 on minimal 10-col hex G1 CSV still adapts cleanly
    g1_min_csv = tmp_path / "g1_minimal_explicit.csv"
    pd.DataFrame(g1_rows)[mock_cols + ["label"]].to_csv(g1_min_csv, index=False)
    rep_g1_explicit = verify_external_tensor_source(
        g1_min_csv, expected_profile="hcrl_frame_18", payload_encoding="hex"
    )
    assert rep_g1_explicit.overall_status == "PASS"

    # 3) G2 18 / 22 / 23 feature CSVs auto-detect accurately without --profile
    for prof_name in ("hcrl_frame_18", "b2_baseline_b_22", "b2_baseline_a_23"):
        p_spec = get_feature_spec(prof_name)  # type: ignore[arg-type]
        p_csv = tmp_path / f"g2_{prof_name}.csv"
        df_p = pd.DataFrame(
            np.arange(10 * p_spec.n_features, dtype=np.float32).reshape(10, p_spec.n_features),
            columns=list(p_spec.feature_order),
        )
        df_p["label"] = [i % 2 for i in range(10)]
        df_p.to_csv(p_csv, index=False)
        rep_p = verify_external_tensor_source(p_csv)
        assert rep_p.overall_status == "PASS" and rep_p.exit_code == 0
        fo_p = [it for it in rep_p.items if it.check_id == "EXT_FEATURE_ORDER_INTEGRITY"]
        assert len(fo_p) == 1 and fo_p[0].metrics["profile"] == prof_name

    # 4) Case-insensitive NA/NaN/null/none strings in CSV are flagged cleanly as FAIL
    na_df = df_mock10.astype(object).copy()
    na_df.iloc[0, 0] = "NaN"
    na_df.iloc[1, 1] = "NULL"
    na_df.iloc[2, 2] = "none"
    na_csv = tmp_path / "mock10_na_tokens.csv"
    na_df.to_csv(na_csv, index=False)
    rep_na = verify_external_tensor_source(na_csv)
    assert rep_na.overall_status == "FAIL" and rep_na.exit_code == 1
    assert any(it.check_id.endswith("_FINITE") and it.status == "FAIL" for it in rep_na.items)


def test_group_c_c2_directory_x_y_npy_support_and_cli(tmp_path):
    # 1) Minimal X.npy + y.npy folder WITHOUT report.json auto-detects 22 and 23 feature profiles
    for prof_name in ("b2_baseline_b_22", "b2_baseline_a_23"):
        p_spec = get_feature_spec(prof_name)  # type: ignore[arg-type]
        c2_dir = tmp_path / f"c2_minimal_{prof_name}"
        c2_dir.mkdir()
        X_arr = np.arange(18 * p_spec.n_features, dtype=np.float32).reshape(18, p_spec.n_features)
        y_arr = np.array([i % 2 for i in range(18)], dtype=np.int64)
        np.save(c2_dir / "X.npy", X_arr)
        np.save(c2_dir / "y.npy", y_arr)

        rep = verify_external_tensor_source(c2_dir)
        assert rep.overall_status == "PASS" and rep.exit_code == 0
        assert rep.artifact_paths["x_npy"].endswith("X.npy")
        assert rep.artifact_paths["y_npy"].endswith("y.npy")
        assert "external_features" in rep.tensor_summaries
        assert "external_labels" in rep.tensor_summaries
        fo = [it for it in rep.items if it.check_id == "EXT_FEATURE_ORDER_INTEGRITY"]
        assert len(fo) == 1 and fo[0].metrics["profile"] == prof_name

    # 2) Folder with C2-style report.json (5-class hcrl_frame_18 multiclass) + explicit override check
    mc_spec = get_feature_spec("hcrl_frame_18")
    mc_dir = tmp_path / "c2_multiclass_dir"
    mc_dir.mkdir()
    X_mc = np.arange(15 * mc_spec.n_features, dtype=np.float32).reshape(15, mc_spec.n_features)
    y_mc = np.array([i % 5 for i in range(15)], dtype=np.int64)
    np.save(mc_dir / "X.npy", X_mc)
    np.save(mc_dir / "y.npy", y_mc)
    (mc_dir / "report.json").write_text(
        json.dumps(
            {
                "profile": "hcrl_frame_18",
                "feature_order": list(mc_spec.feature_order),
                "label_mode": "multiclass",
                "label_mapping": {
                    "mode": "multiclass",
                    "mapping": {"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    rep_mc = verify_external_tensor_source(mc_dir)
    assert rep_mc.overall_status == "PASS" and rep_mc.exit_code == 0
    assert any(it.check_id == "EXT_METADATA_FEATURE_ORDER" and it.status == "PASS" for it in rep_mc.items)

    # Explicit binary task_mode override must flag multiclass labels {2, 3, 4} as FAIL
    rep_mc_as_bin = verify_external_tensor_source(mc_dir, task_mode="binary")
    assert rep_mc_as_bin.overall_status == "FAIL" and rep_mc_as_bin.exit_code == 1

    # 3) 3D sequence X.npy + y.npy folder passes cleanly
    seq_dir = tmp_path / "c2_seq3d_dir"
    seq_dir.mkdir()
    np.save(seq_dir / "X.npy", np.arange(6 * 4 * 22, dtype=np.float32).reshape(6, 4, 22))
    np.save(seq_dir / "y.npy", np.array([0, 1, 0, 1, 0, 1], dtype=np.int64))
    assert verify_external_tensor_source(seq_dir).overall_status == "PASS"

    # 4) Controlled failure modes inside X.npy + y.npy directory
    # (a) Missing y.npy
    miss_dir = tmp_path / "c2_missing_y"
    miss_dir.mkdir()
    np.save(miss_dir / "X.npy", np.ones((4, 22), dtype=np.float32))
    rep_miss = verify_external_tensor_source(miss_dir)
    assert rep_miss.overall_status == "FAIL" and rep_miss.exit_code == 1
    assert any(it.check_id == "EXT_NPY_PAIR_PRESENT" and it.status == "FAIL" for it in rep_miss.items)

    # (b) IR-07 72 NaN/Inf values in X.npy
    ir07_dir = tmp_path / "c2_ir07_nan_inf"
    ir07_dir.mkdir()
    X_nan = np.arange(40 * 22, dtype=np.float32).reshape(40, 22)
    X_nan[:36, 0] = np.nan
    X_nan[:36, 1] = np.inf
    np.save(ir07_dir / "X.npy", X_nan)
    np.save(ir07_dir / "y.npy", np.array([i % 2 for i in range(40)], dtype=np.int64))
    rep_ir07 = verify_external_tensor_source(ir07_dir, expected_profile="b2_baseline_b_22")
    assert rep_ir07.overall_status == "FAIL" and rep_ir07.exit_code == 1
    fin = [it for it in rep_ir07.items if it.check_id.endswith("_FINITE")]
    assert len(fin) == 1 and fin[0].metrics["nan_count"] == 36 and fin[0].metrics["posinf_count"] == 36

    # (c) Out-of-bounds fake label y=999
    oob_dir = tmp_path / "c2_oob_label"
    oob_dir.mkdir()
    np.save(oob_dir / "X.npy", np.arange(10 * 22, dtype=np.float32).reshape(10, 22))
    y_oob = np.array([i % 2 for i in range(10)], dtype=np.int64)
    y_oob[0] = 999
    np.save(oob_dir / "y.npy", y_oob)
    assert verify_external_tensor_source(oob_dir).overall_status == "FAIL"

    # (d) Wrong dtype (float64) & mismatched batch length
    bad_dtype_dir = tmp_path / "c2_bad_dtype"
    bad_dtype_dir.mkdir()
    np.save(bad_dtype_dir / "X.npy", np.arange(10 * 22, dtype=np.float64).reshape(10, 22))
    np.save(bad_dtype_dir / "y.npy", np.zeros(8, dtype=np.int64))
    rep_dt = verify_external_tensor_source(bad_dtype_dir)
    assert rep_dt.overall_status == "FAIL"
    assert any(it.check_id.endswith("_DTYPE") and it.status == "FAIL" for it in rep_dt.items)
    assert any(it.check_id.endswith("_LABEL_PAIR") and it.status == "FAIL" for it in rep_dt.items)

    # (e) Tampered report.json feature_order
    bad_meta_dir = tmp_path / "c2_bad_meta"
    bad_meta_dir.mkdir()
    np.save(bad_meta_dir / "X.npy", X_mc)
    np.save(bad_meta_dir / "y.npy", y_mc)
    (bad_meta_dir / "report.json").write_text(
        json.dumps({"profile": "hcrl_frame_18", "feature_order": ["wrong_col"], "label_mode": "multiclass"}),
        encoding="utf-8",
    )
    rep_bm = verify_external_tensor_source(bad_meta_dir)
    assert rep_bm.overall_status == "FAIL"
    assert any(it.check_id == "EXT_METADATA_FEATURE_ORDER" and it.status == "FAIL" for it in rep_bm.items)

    # 5) End-to-end CLI invocation with --c1-c2-output pointing to a folder
    script = Path(__file__).resolve().parents[1] / "examples" / "sanity_check_input_tensor.py"
    valid_dir = tmp_path / "c2_minimal_b2_baseline_b_22"
    p_cli_ok = subprocess.run(
        [
            sys.executable,
            str(script),
            "--c1-c2-output",
            str(valid_dir),
            "--output-dir",
            str(tmp_path / "cli_out_ok"),
            "--artifacts-dir",
            str(tmp_path / "cli_art_ok"),
            "--real-data-dir",
            str(tmp_path / "no_raw"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cli_ok.returncode == 0, p_cli_ok.stderr + p_cli_ok.stdout

    p_cli_fail = subprocess.run(
        [
            sys.executable,
            str(script),
            "--c1-c2-output",
            str(ir07_dir),
            "--output-dir",
            str(tmp_path / "cli_out_fail"),
            "--artifacts-dir",
            str(tmp_path / "cli_art_fail"),
            "--real-data-dir",
            str(tmp_path / "no_raw"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cli_fail.returncode == 1


def test_group_c_csv_mapped_label_validation_and_oob_detection(tmp_path: Path) -> None:
    """Ensure C1/C2 features_with_label.csv using 'mapped_label' is validated and catches OOB labels."""
    cols = list(get_feature_spec("hcrl_frame_18").feature_order) + ["mapped_label"]
    valid_rows = [
        [304, 3, 16, 0, 255, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, i % 2]
        for i in range(10)
    ]
    valid_csv = tmp_path / "c1_features_with_label_ok.csv"
    pd.DataFrame(valid_rows, columns=cols).to_csv(valid_csv, index=False, encoding="utf-8-sig")
    rep_ok = verify_external_tensor_source(valid_csv, expected_profile="hcrl_frame_18", task_mode="binary")
    assert rep_ok.overall_status == "PASS"
    assert any(it.check_id == "GROUP_C_OUTPUT_LABEL_PAIR" and it.status == "PASS" for it in rep_ok.items)

    bad_rows = [
        [304, 3, 16, 0, 255, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 999]
        for _ in range(10)
    ]
    bad_csv = tmp_path / "c1_features_with_label_bad.csv"
    pd.DataFrame(bad_rows, columns=cols).to_csv(bad_csv, index=False, encoding="utf-8-sig")
    rep_bad = verify_external_tensor_source(bad_csv, expected_profile="hcrl_frame_18", task_mode="binary")
    assert rep_bad.overall_status == "FAIL"
    assert any(it.check_id == "GROUP_C_OUTPUT_LABEL_PAIR" and it.status == "FAIL" for it in rep_bad.items)


