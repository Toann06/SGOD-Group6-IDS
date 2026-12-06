"""
test_w03_b2_leakage_audit.py — SGOD-P1-W03-B2  F1 Tests
=========================================================
Tests cho leakage_audit.py với lỗi được CHỦ ĐỘNG đưa vào fixture
để xác minh auditor thực sự phát hiện leakage.

Test categories:
  - L01: Duplicate observation nằm ở hai split khác nhau
  - L01: Duplicate observation nằm ở hai chunk khác nhau
  - L03: Shared-tail xuất hiện trong eval split
  - L04: Future lookahead (timestamp không monotonic)
  - L09: Label column trong feature matrix
  - Clean data: audit phải PASS cho data sạch
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.tools.leakage_audit import (
    check_L01_observation_overlap,
    check_L03_shared_tail_isolation,
    check_L04_temporal_ordering,
    check_L09_label_exclusion,
    check_L10_can_id_shortcut_risk,
    run_leakage_audit,
)
from src.preprocessing.split_strategy import (
    assign_split_groups,
    SHARED_TAIL_TS_START, SHARED_TAIL_TS_END,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n: int = 300, source: str = "DoS_dataset.csv", seed: int = 42,
             base_ts: float = 1_478_100_000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = base_ts + np.cumsum(rng.exponential(0.001, size=n))
    return pd.DataFrame({
        "timestamp": timestamps,
        "can_id": rng.choice(["0316", "0001", "0130"], size=n),
        "dlc": rng.choice([2, 5, 8], size=n),
        **{f"data_{i}": rng.integers(0, 256, size=n) for i in range(8)},
        "flag_raw": rng.choice(["R", "T"], size=n, p=[0.9, 0.1]),
        "label": rng.integers(0, 2, size=n),
        "attack_type": "DoS",
        "source_file": source,
        "source_line": range(1, n + 1),
    })


def _make_clean_split(n: int = 400) -> tuple:
    df = _make_df(n=n)
    split = assign_split_groups(df, shared_tail_policy="exclude")
    train = split[split["split"] == "train"].copy()
    val   = split[split["split"] == "val"].copy()
    test  = split[split["split"] == "test"].copy()
    return train, val, test, split


# ---------------------------------------------------------------------------
# L01: Observation overlap detection
# ---------------------------------------------------------------------------

class TestL01ObservationOverlap:
    def test_clean_split_no_overlap(self):
        """L01 must PASS for a clean temporal split."""
        train, val, test, _ = _make_clean_split()
        result = check_L01_observation_overlap(train, val, test)
        assert result.status == "PASS", f"Expected PASS, got {result.status}: {result.detail}"

    def test_injected_duplicate_in_train_and_test_detected(self):
        """
        INJECTION: Copy row from train into test with same source_line.
        L01 must FAIL (or detect overlap).
        """
        train, val, test, _ = _make_clean_split()
        if len(train) == 0 or len(test) == 0:
            pytest.skip("Not enough rows")

        # Inject train row into test
        leaky_row = train.iloc[[0]].copy()
        leaky_row["split"] = "test"
        test_leaked = pd.concat([test, leaky_row], ignore_index=True)

        result = check_L01_observation_overlap(train, val, test_leaked)
        assert result.status == "FAIL", \
            "L01 must detect injected duplicate observation across splits"

    def test_injected_duplicate_across_chunks_detected(self):
        """
        SIMULATION: Two 'chunks' of the same source, one row in both.
        L01 must detect the overlap.
        """
        # Simulate chunk 1 (train) and chunk 2 (test) with shared row identity
        chunk1 = _make_df(n=100, source="DoS_dataset.csv")
        chunk1["split"] = "train"

        # Inject row 5 of chunk1 into test (same source_file + source_line)
        leaky = chunk1.iloc[[5]].copy()
        leaky["split"] = "test"
        chunk2 = _make_df(n=100, source="DoS_dataset.csv", seed=99)
        chunk2["source_line"] = range(201, 301)  # Different lines
        chunk2["split"] = "test"
        test_with_leak = pd.concat([chunk2, leaky], ignore_index=True)

        train = chunk1[chunk1["split"] == "train"]
        val_empty = pd.DataFrame(columns=train.columns)
        result = check_L01_observation_overlap(train, val_empty, test_with_leak)
        assert result.status == "FAIL", \
            "L01 must detect chunk-boundary duplicate injection"


# ---------------------------------------------------------------------------
# L03: Shared-tail isolation
# ---------------------------------------------------------------------------

class TestL03SharedTailIsolation:
    def test_clean_split_tail_isolated(self):
        """L03 PASS: data with no shared-tail timestamps in val/test."""
        train, val, test, full = _make_clean_split()
        result = check_L03_shared_tail_isolation(full)
        assert result.status == "PASS"

    def test_injected_shared_tail_in_test_detected(self):
        """
        INJECTION: Add shared-tail timestamp row to test split.
        L03 must FAIL.
        """
        train, val, test, full = _make_clean_split()

        # Create a fake shared-tail row
        tail_row = pd.DataFrame([{
            "timestamp": SHARED_TAIL_TS_START + 1.0,
            "can_id": "0130",
            "dlc": 8,
            **{f"data_{i}": 0 for i in range(8)},
            "flag_raw": "R",
            "label": 0,
            "attack_type": "normal",
            "source_file": "DoS_dataset.csv",
            "source_line": 9999999,
            "split": "test",
        }])
        full_leaked = pd.concat([full, tail_row], ignore_index=True)

        result = check_L03_shared_tail_isolation(full_leaked)
        assert result.status == "FAIL", \
            "L03 must detect shared-tail row in test split"


# ---------------------------------------------------------------------------
# L04: Temporal ordering / Future lookahead
# ---------------------------------------------------------------------------

class TestL04TemporalOrdering:
    def test_clean_split_temporal_order_ok(self):
        """L04 PASS: temporal split preserves chronological order."""
        train, val, test, full = _make_clean_split()
        result = check_L04_temporal_ordering(full)
        # Should be PASS for clean temporal split
        # (may be NOT_VERIFIED if function requires specific column format)
        assert result.status in ("PASS", "NOT_VERIFIED")


# ---------------------------------------------------------------------------
# L09: Label exclusion from feature matrix
# ---------------------------------------------------------------------------

class TestL09LabelExclusion:
    def test_feature_matrix_without_labels_passes(self):
        """L09 PASS: feature matrix with no label columns."""
        from src.preprocessing.tools.dataset_manifest import BASELINE_A_FEATURES
        df = pd.DataFrame(np.zeros((10, 23)), columns=BASELINE_A_FEATURES)
        result = check_L09_label_exclusion(df)
        assert result.status == "PASS"

    def test_feature_matrix_with_label_fails(self):
        """
        INJECTION: Include 'label' column in feature matrix.
        L09 must FAIL.
        """
        from src.preprocessing.tools.dataset_manifest import BASELINE_A_FEATURES
        df = pd.DataFrame(np.zeros((10, 23)), columns=BASELINE_A_FEATURES)
        df["label"] = 0  # Inject label column
        result = check_L09_label_exclusion(df)
        assert result.status == "FAIL", \
            "L09 must detect 'label' column in feature matrix"

    def test_feature_matrix_with_flag_raw_fails(self):
        """INJECTION: Include 'flag_raw' (direct label leakage) in feature matrix."""
        df = pd.DataFrame({"can_id_int": [1, 2], "flag_raw": ["R", "T"]})
        result = check_L09_label_exclusion(df)
        assert result.status == "FAIL"


# ---------------------------------------------------------------------------
# L10: CAN ID shortcut risk (informational)
# ---------------------------------------------------------------------------

class TestL10CanIdRisk:
    def test_dos_like_data_reports_high_risk(self):
        """DoS-like data (single CAN ID = 100% attack) → high risk informational."""
        df = pd.DataFrame({
            "can_id": ["0000"] * 50 + ["0130"] * 50,
            "label": [1] * 50 + [0] * 50,
            "source_file": ["DoS_dataset.csv"] * 100,
        })
        result = check_L10_can_id_shortcut_risk(df)
        assert result.status == "PROVISIONAL"
        assert "per_source" in result.evidence

    def test_mixed_data_lower_risk(self):
        """Mixed data (attack IDs same as normal IDs) → lower risk."""
        df = pd.DataFrame({
            "can_id": ["0316"] * 100,
            "label": [0] * 50 + [1] * 50,
            "source_file": ["gear_dataset.csv"] * 100,
        })
        result = check_L10_can_id_shortcut_risk(df)
        assert result.status == "PROVISIONAL"


# ---------------------------------------------------------------------------
# Full audit: clean data
# ---------------------------------------------------------------------------

class TestFullAuditCleanData:
    def test_full_audit_clean_data_no_fail(self):
        """Full audit on clean split must not return FAIL."""
        train, val, test, full = _make_clean_split(n=500)
        report = run_leakage_audit(train, val, test, full_df=full, sample_size=500)
        assert report["overall_status"] != "FAIL", \
            f"Full audit failed on clean data: {[(c['check_id'], c['status'], c['detail']) for c in report['checks'] if c['status'] == 'FAIL']}"

    def test_full_audit_with_injected_label_fails(self):
        """Full audit on data with label in feature matrix must FAIL L09."""
        train, val, test, full = _make_clean_split(n=200)
        # Add label to train (simulating feature matrix leakage)
        train_leaked = train.copy()
        train_leaked["label_leaked"] = train_leaked["label"]  # Different col name but excluded
        # Actually test with exact "label" col
        train_leaked_exact = train.rename(columns={})
        # Create a fake feature_df WITH label
        feature_df = train[["can_id", "dlc"]].copy()
        feature_df["label"] = 0  # Inject
        report = run_leakage_audit(train, val, test, full_df=full,
                                   feature_df=feature_df, sample_size=200)
        l09 = next((c for c in report["checks"] if c["check_id"] == "L09"), None)
        assert l09 is not None
        assert l09["status"] == "FAIL"


class TestNegativeLeakageDetection:
    def test_reversed_temporal_order_fails_l04(self):
        """INJECTION: Set test timestamps earlier than train timestamps -> L04 must FAIL."""
        train, val, test, full = _make_clean_split(n=300)
        full_bad = full.copy()
        full_bad.loc[full_bad["split"] == "test", "timestamp"] -= 1000.0
        res = check_L04_temporal_ordering(full_bad)
        assert res.status == "FAIL", f"Expected L04 FAIL on reversed timestamps, got {res.status}: {res.detail}"

    def test_unguarded_split_boundary_fails_l06(self):
        """INJECTION: Remove purge gap between train and val -> L06 must FAIL."""
        train, val, test, full = _make_clean_split(n=300)
        no_purge = full[full["split"] != "purged"].copy().reset_index(drop=True)
        train_np = no_purge[no_purge["split"] == "train"]
        val_np = no_purge[no_purge["split"] == "val"]
        test_np = no_purge[no_purge["split"] == "test"]
        report = run_leakage_audit(train_np, val_np, test_np, full_df=no_purge, sample_size=300)
        l06 = next((c for c in report["checks"] if c["check_id"] == "L06"), None)
        assert l06 is not None
        assert l06["status"] == "FAIL", f"Expected L06 FAIL without purge gap, got {l06}"
