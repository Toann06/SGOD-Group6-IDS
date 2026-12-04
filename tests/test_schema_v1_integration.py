"""Tests for A2 Schema 1.0.0, B1/B2 adapter integration, hex/DLC parsing, labels, and streaming."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.a2_input_spec.adapter import (
    AdapterParseError,
    adapt_normalized_to_features,
    parse_can_id_value,
    parse_payload_byte_value,
    stream_normalized_csv,
)
from src.a2_input_spec.feature_config import (
    EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS,
    INTEGRATION_SCHEMA_VERSION,
    NORMALIZED_COLUMNS_18,
    FeatureSpec,
    get_feature_spec,
)
from src.a2_input_spec.label_mapping import InvalidLabelError, LabelMapper
from src.a2_input_spec.preprocessing import (
    ArtifactCompatibilityError,
    IDSPreprocessingPipeline,
    run_integrated_v1_pipeline,
    stream_transform_normalized_csv,
)
from src.a2_input_spec.schema import (
    DataLeakageError,
    MissingFeaturesError,
    validate_normalized_input_dataframe,
)


def _make_b1_like_stream(n_per_source: int = 24) -> pd.DataFrame:
    rows = []
    specs = [
        ("DoS_dataset.csv", "0000", "dos", 8),
        ("Fuzzy_dataset.csv", "00df", "fuzzy", 5),
        ("normal_run_data.txt", "0350", "normal", 2),
    ]
    for fname, atk_id, atk_type, dlc in specs:
        base_ts = 1478198000.0 if fname != "normal_run_data.txt" else 1479121434.0
        for i in range(n_per_source):
            is_atk = (fname != "normal_run_data.txt") and (i % 4 == 2)
            cid = atk_id if is_atk else "0130"
            row_dlc = 8 if is_atk else dlc
            lbl = 1 if is_atk else 0
            a_type = atk_type if is_atk else "normal"
            flag = "" if fname == "normal_run_data.txt" else ("T" if is_atk else "R")
            prov = "inferred_from_source" if fname == "normal_run_data.txt" else "observed_flag"
            row = {
                "timestamp": f"{base_ts + i * 0.005:.6f}",
                "can_id": cid,
                "dlc": row_dlc,
                "flag_raw": flag,
                "label": lbl,
                "attack_type": a_type,
                "source_file": fname,
                "source_line": i + 1,
                "label_provenance": prov,
                "segment_id": 0,
            }
            for b in range(8):
                if b < row_dlc:
                    # Include hex 'fe', '0a', '10' (=16), and real '00' inside DLC
                    row[f"data_{b}"] = "fe" if (is_atk and b == 0) else ("10" if b == 1 else "00")
                else:
                    row[f"data_{b}"] = ""
            rows.append(row)
    return pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS_18))


def test_schema_v1_profiles_and_exclusion():
    assert get_feature_spec("mock_10").schema_version == "0.1.0-mock"
    frame_spec = get_feature_spec("hcrl_frame_18")
    base_a = get_feature_spec("b2_baseline_a_23")
    base_b = get_feature_spec("b2_baseline_b_22")

    assert frame_spec.schema_version == INTEGRATION_SCHEMA_VERSION
    assert frame_spec.n_features == 18
    assert base_a.n_features == 23
    assert base_b.n_features == 22
    assert "can_id_int" in base_a.feature_order
    assert "can_id_int" not in base_b.feature_order
    for fspec in (frame_spec, base_a, base_b):
        assert not set(fspec.feature_order).intersection(EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS)


def test_hex_byte_and_can_id_adapter_fixes_b2_numeric_bug():
    # 'fe' -> 254, '10' -> 16 (hex!), '043f' -> 1087
    assert parse_can_id_value("043f") == 0x43F
    assert parse_can_id_value("0x0130") == 0x130
    assert parse_payload_byte_value("fe", prefer_hex_strings=True)[0] == 254.0
    assert parse_payload_byte_value("10", prefer_hex_strings=True)[0] == 16.0
    assert parse_payload_byte_value("", prefer_hex_strings=True)[0] is None

    df = pd.DataFrame(
        [
            {
                "timestamp": "10.001000",
                "can_id": "043f",
                "dlc": 2,
                "data_0": "fe",
                "data_1": "00",
                "data_2": "",
                "data_3": "",
                "data_4": "",
                "data_5": "",
                "data_6": "",
                "data_7": "",
                "label": 0,
            }
        ]
    )
    adapted, _ = adapt_normalized_to_features(df, include_can_id=True, include_temporal=False)
    row = adapted.features_df.iloc[0]
    assert row["can_id_int"] == 0x43F
    assert row["data_0"] == 254.0
    assert row["data_1"] == 0.0
    assert row["payload_mask_0"] == 1.0
    assert row["payload_mask_1"] == 1.0  # distinguishes real 0x00 from padding
    assert row["data_2"] == 0.0
    assert row["payload_mask_2"] == 0.0


def test_adapter_rejects_nonzero_bytes_outside_dlc():
    df = pd.DataFrame(
        [
            {
                "can_id": "0130",
                "dlc": 2,
                "data_0": "01",
                "data_1": "02",
                "data_2": "ff",  # invalid non-zero outside dlc=2
                "data_3": "",
                "data_4": "",
                "data_5": "",
                "data_6": "",
                "data_7": "",
            }
        ]
    )
    with pytest.raises(AdapterParseError, match="outside|dlc"):
        adapt_normalized_to_features(df, strict_padding=True)


def test_hcrl_label_mapper_no_silent_coerce_or_drop():
    bin_map = LabelMapper.for_hcrl("binary")
    mc_map = LabelMapper.for_hcrl("multiclass")
    assert bin_map.num_classes == 2
    assert mc_map.num_classes == 5
    assert list(mc_map.transform(["normal", "dos", "fuzzy", "gear", "rpm"])) == [0, 1, 2, 3, 4]
    with pytest.raises(InvalidLabelError):
        mc_map.transform(["normal", "unknown_attack_xyz"])
    with pytest.raises(InvalidLabelError):
        bin_map.transform([0, None])


def test_validate_normalized_schema_blocks_targets_in_inference():
    df = _make_b1_like_stream(10).drop(columns=["label"])
    with pytest.raises(DataLeakageError, match="flag_raw|attack_type"):
        validate_normalized_input_dataframe(df, require_label=False)

    with pytest.raises(MissingFeaturesError):
        validate_normalized_input_dataframe(df.drop(columns=["data_3"]), require_label=False)


def test_integrated_pipeline_runs_all_profiles_binary_and_multiclass():
    df = _make_b1_like_stream(30)
    res_frame = run_integrated_v1_pipeline(
        df, feature_profile="hcrl_frame_18", task_mode="binary"
    )
    assert res_frame.X_train.shape[1] == 18
    assert res_frame.X_train.dtype == np.float32
    assert res_frame.y_train.dtype == np.int64
    assert res_frame.leakage_audit.overall_status == "PASS_WITH_WARNINGS"  # CAN ID shortcut warning
    assert res_frame.leakage_audit.scaler_train_only_ok is True

    res_b2b = run_integrated_v1_pipeline(
        df, feature_profile="b2_baseline_b_22", task_mode="multiclass"
    )
    assert res_b2b.X_train.shape[1] == 22
    assert set(np.unique(res_b2b.y_train)).issubset({0, 1, 2, 3, 4})
    assert res_b2b.leakage_audit.overall_status == "PASS"  # No CAN ID shortcut warning
    assert res_b2b.leakage_audit.window_boundary_reset_ok is True


def test_streaming_csv_matches_in_memory_and_reads_b1_fixture_outputs(tmp_path):
    df = _make_b1_like_stream(12)
    csv_path = tmp_path / "stream_norm.csv"
    df.to_csv(csv_path, index=False)

    # Full in-memory adaptation
    full_batch, _ = adapt_normalized_to_features(df, include_can_id=True, include_temporal=True)

    # Chunked streaming adaptation (chunksize=7 crossing source & DLC boundaries)
    chunks = list(
        stream_normalized_csv(csv_path, chunksize=7, include_can_id=True, include_temporal=True)
    )
    streamed_feat = pd.concat([c.features_df for c in chunks], ignore_index=True)
    assert streamed_feat.shape == full_batch.features_df.shape
    np.testing.assert_allclose(
        streamed_feat.fillna(-999.0).to_numpy(),
        full_batch.features_df.fillna(-999.0).to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    # Also test fitted streaming transformation
    res = run_integrated_v1_pipeline(df, feature_profile="b2_baseline_a_23", task_mode="binary")
    streamed_X = [
        X_c
        for X_c, _, _ in stream_transform_normalized_csv(
            csv_path, fitted_pipeline=res.pipeline, chunksize=11
        )
    ]
    assert sum(len(x) for x in streamed_X) == len(df)
    assert all(x.dtype == np.float32 and x.shape[1] == 23 for x in streamed_X)

    # Validate actual B1 normalized fixture CSVs if present in sibling workspace folder
    b1_fix_dir = (
        Path(__file__).resolve().parents[2]
        / "SGOD-P1-W02-B1"
        / "SGOD-P1-W02-B1"
        / "outputs"
        / "preprocess_fixture"
    )
    if b1_fix_dir.is_dir():
        fix_dfs = [pd.read_csv(p, dtype=str) for p in sorted(b1_fix_dir.glob("*.normalized.csv"))]
        assert len(fix_dfs) == 5
        merged_fix = pd.concat(fix_dfs, ignore_index=True)
        rep = validate_normalized_input_dataframe(merged_fix, require_label=True)
        assert rep.row_count == 12
        adapted_fix, _ = adapt_normalized_to_features(merged_fix, include_can_id=True, include_temporal=True)
        assert adapted_fix.report.provenance_counts == {"observed": 10, "inferred": 2}
        # Fuzzy line 2 had '00df', 'ff', 'ee'... -> verify hex decoded correctly (0xff=255.0)
        fuzzy_rows = merged_fix[merged_fix["attack_type"] == "fuzzy"]
        assert len(fuzzy_rows) == 1
        fuzzy_idx = fuzzy_rows.index[0]
        assert adapted_fix.features_df.loc[fuzzy_idx, "data_0"] == 255.0
        assert adapted_fix.features_df.loc[fuzzy_idx, "can_id_int"] == 0xDF


def test_string_timestamp_sorts_chronologically_in_integrated_pipeline():
    # Out-of-order string timestamps spanning single-digit (<10) and double-digit (>=10) values
    rows = []
    ts_values = [5.0 + 0.5 * i for i in range(24)]
    for i, ts in enumerate(reversed(ts_values)):
        rows.append(
            {
                "source_file": "DoS_dataset.csv",
                "record_id": f"rec_{i:04d}",
                "timestamp": f"{ts:.6f}",
                "can_id": "0000" if i % 4 == 0 else "0350",
                "dlc": "8",
                "data_0": "05",
                "data_1": "10",
                "data_2": "00",
                "data_3": "00",
                "data_4": "00",
                "data_5": "00",
                "data_6": "00",
                "data_7": "00",
                "label": "attack" if i % 4 == 0 else "normal",
                "attack_type": "dos" if i % 4 == 0 else "normal",
                "label_provenance": "observed",
            }
        )
    df = pd.DataFrame(rows)
    res = run_integrated_v1_pipeline(
        df,
        feature_profile="b2_baseline_a_23",
        task_mode="binary",
        split_policy="purged_temporal",
    )
    assert res.leakage_audit.overall_status in {"PASS", "PASS_WITH_WARNINGS"}
    assert res.leakage_audit.window_boundary_reset_ok is True
    assert res.leakage_audit.temporal_inversion_sources == []
    # Exactly 3 split transitions (train -> purged -> val -> test) and zero backwards-timestamp resets
    assert res.adapter_report.boundary_resets == 3


def test_load_and_transform_normalized_batch_v1_artifact(tmp_path):
    df = _make_b1_like_stream(20)
    res = run_integrated_v1_pipeline(
        df,
        feature_profile="b2_baseline_a_23",
        task_mode="multiclass",
    )
    art_path = tmp_path / "b2_baseline_a_v1.joblib"
    _, meta_path = res.pipeline.save(art_path)

    # Load Schema 1.0.0 artifact without passing expected_spec manually
    loaded = IDSPreprocessingPipeline.load(art_path)
    assert loaded.spec.schema_version == INTEGRATION_SCHEMA_VERSION
    assert loaded.spec.n_features == 23

    # Direct B1/B2 hex inference without target column
    infer_df = df.drop(columns=["label", "attack_type", "flag_raw"]).head(6)
    X_inf = loaded.transform_normalized_batch(infer_df)
    assert X_inf.shape == (6, 23)
    assert X_inf.dtype == np.float32

    # Inference with target leakage columns present must fail loudly
    with pytest.raises(DataLeakageError, match="label"):
        loaded.transform_normalized_batch(df.head(4))

    # Tampered sidecar metadata must raise ArtifactCompatibilityError
    meta_path.write_text('{"schema_version": "0.0.0-bad", "feature_order": []}', encoding="utf-8")
    with pytest.raises(ArtifactCompatibilityError, match="Sidecar metadata"):
        IDSPreprocessingPipeline.load(art_path)
