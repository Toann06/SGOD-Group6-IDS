"""Tests for comprehensive Section 10 Data Leakage checks on A2 v1.0.0."""

import numpy as np
import pandas as pd

from src.a2_input_spec.feature_config import (
    HCRL_SHARED_TAIL_TS_START,
    NORMALIZED_COLUMNS_18,
    get_feature_spec,
)
from src.a2_input_spec.leakage_audit import audit_pipeline_leakage
from src.a2_input_spec.preprocessing import purged_temporal_split, run_integrated_v1_pipeline
from src.a2_input_spec.tensor_validation import build_causal_3d_sequences


def _build_tail_and_main_df() -> pd.DataFrame:
    rows = []
    for fname in ("DoS_dataset.csv", "Fuzzy_dataset.csv"):
        # Normal traffic + attack before gap
        for i in range(40):
            is_atk = 10 <= i < 18
            rows.append(
                {
                    "timestamp": f"{1478198000.0 + i * 0.01:.6f}",
                    "can_id": "0000" if (is_atk and fname == "DoS_dataset.csv") else "0130",
                    "dlc": 8,
                    **{f"data_{b}": "aa" for b in range(8)},
                    "flag_raw": "T" if is_atk else "R",
                    "label": 1 if is_atk else 0,
                    "attack_type": ("dos" if fname == "DoS_dataset.csv" else "fuzzy") if is_atk else "normal",
                    "source_file": fname,
                    "source_line": i + 1,
                    "label_provenance": "observed_flag",
                    "segment_id": 0,
                }
            )
        # Shared tail identical across both CSVs after >1s gap
        for j in range(15):
            ts = HCRL_SHARED_TAIL_TS_START + j * 0.01
            rows.append(
                {
                    "timestamp": f"{ts:.6f}",
                    "can_id": "0316",
                    "dlc": 8,
                    **{f"data_{b}": "01" for b in range(8)},
                    "flag_raw": "R",
                    "label": 0,
                    "attack_type": "normal",
                    "source_file": fname,
                    "source_line": 100 + j,
                    "label_provenance": "observed_flag",
                    "segment_id": 1,
                }
            )
    return pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS_18))


def test_shared_tail_excluded_prevents_temporal_inversion_and_overlap():
    df = _build_tail_and_main_df()
    res = run_integrated_v1_pipeline(
        df,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        shared_tail_policy="exclude",
    )
    assert res.split_counts.get("excluded_shared_tail", 0) == 30
    assert res.leakage_audit.shared_tail_violations == 0
    assert res.leakage_audit.temporal_inversion_sources == []
    assert all(v == 0 for v in res.leakage_audit.observation_identity_overlap_pairs.values())
    assert res.leakage_audit.window_boundary_reset_ok is True
    assert res.leakage_audit.scaler_train_only_ok is True
    assert res.leakage_audit.overall_status == "PASS"


def test_leakage_audit_catches_forbidden_columns_overlap_and_temporal_inversion():
    spec = get_feature_spec("hcrl_frame_18")
    # Simulate bad feature list with metadata + bad splits with shared observation
    meta_tr = pd.DataFrame(
        [
            {"source_file": "DoS_dataset.csv", "source_line": 1, "timestamp": "100.0"},
            {"source_file": "DoS_dataset.csv", "source_line": 2, "timestamp": "200.0"},
        ]
    )
    meta_te = pd.DataFrame(
        [
            {"source_file": "DoS_dataset.csv", "source_line": 2, "timestamp": "150.0"},
        ]
    )
    report = audit_pipeline_leakage(
        feature_columns=list(spec.feature_order) + ["label_provenance", "segment_id"],
        train_meta=meta_tr,
        test_meta=meta_te,
    )
    assert report.overall_status == "FAIL"
    assert report.forbidden_columns_in_features == ["label_provenance", "segment_id"]
    assert report.observation_identity_overlap_pairs["train__test"] >= 1
    assert "DoS_dataset.csv" in report.temporal_inversion_sources


def test_periodic_can_duplicates_are_kept_in_train_without_error():
    df = _build_tail_and_main_df()
    # Duplicate payload frames on normal ECU traffic must NOT be falsely dropped
    res = run_integrated_v1_pipeline(
        df,
        feature_profile="hcrl_frame_18",
        task_mode="binary",
        split_policy="purged_temporal",
        shared_tail_policy="isolate",
    )
    assert res.isolated_shared_tail_count == 30
    total_active = res.X_train.shape[0] + res.X_val.shape[0] + res.X_test.shape[0]
    assert total_active + res.split_counts.get("purged", 0) + 30 == len(df)


def test_purged_temporal_split_reproducible_and_no_window_crosses_segments():
    df = _build_tail_and_main_df()
    # Both shared-tail policies are configurable and yield deterministic results
    res_excl_a = run_integrated_v1_pipeline(
        df,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        shared_tail_policy="exclude",
        gap_frac=0.01,
        random_state=42,
    )
    res_excl_b = run_integrated_v1_pipeline(
        df,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        shared_tail_policy="exclude",
        gap_frac=0.01,
        random_state=42,
    )
    assert res_excl_a.split_counts == res_excl_b.split_counts
    np.testing.assert_allclose(res_excl_a.X_train, res_excl_b.X_train)
    np.testing.assert_array_equal(res_excl_a.y_train, res_excl_b.y_train)
    assert res_excl_a.leakage_audit.temporal_inversion_sources == []
    assert all(v == 0 for v in res_excl_a.leakage_audit.observation_identity_overlap_pairs.values())

    # 3D sequence window builder must NEVER bridge across source_file, split, segment_id, or >1.0s gap
    split_ser = purged_temporal_split(df, gap_frac=0.01, shared_tail_policy="exclude")
    work = df.copy()
    work["split"] = split_ser
    work = work[work["split"].isin(["train", "purged", "val", "test"])].reset_index(drop=True)
    X_mock = np.column_stack(
        [np.arange(len(work), dtype=np.float32), np.zeros(len(work), dtype=np.float32)]
    )
    y_mock = work["label"].to_numpy(dtype=np.int64)
    X_seq, y_seq = build_causal_3d_sequences(
        X_mock,
        y_mock,
        seq_len=4,
        num_classes=2,
        metadata_df=work[["timestamp", "source_file", "split", "segment_id"]],
    )
    assert X_seq.ndim == 3 and X_seq.shape[1:] == (4, 2)
    assert len(y_seq) == len(X_seq)
    for w_idx in range(len(X_seq)):
        start_row = int(X_seq[w_idx, 0, 0])
        end_row = int(X_seq[w_idx, -1, 0])
        assert work["source_file"].iloc[start_row] == work["source_file"].iloc[end_row]
        assert work["split"].iloc[start_row] == work["split"].iloc[end_row]
        assert int(work["segment_id"].iloc[start_row]) == int(work["segment_id"].iloc[end_row])
