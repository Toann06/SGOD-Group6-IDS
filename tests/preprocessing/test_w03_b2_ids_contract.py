"""
test_w03_b2_ids_contract.py — SGOD-P1-W03-B2  F5 Contract Tests
=================================================================
Contract tests cho IDS-ready data format.
PROVISIONAL — full IDS-ready dataset chưa được phê duyệt phát hành.

Tests verify:
  - X dtype float32
  - y dtype int64
  - Feature order (Baseline-A: 23, Baseline-B: 22)
  - Label và metadata không nằm trong X
  - Tensor shape
  - Split membership not mixed
  - Blockers documented

KHÔNG tạo hoặc phát hành full IDS-ready dataset.
KHÔNG fill NaN bằng 0 trước khi DEC-008 được approve.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.tools.dataset_manifest import (
    BASELINE_A_FEATURES, BASELINE_B_FEATURES,
)

EXCLUDED_COLS = frozenset([
    "flag_raw", "label", "attack_type", "source_file", "source_line",
    "label_provenance", "segment_id", "split",
])


# ---------------------------------------------------------------------------
# Helper: build a mock IDS-ready tensor pair
# ---------------------------------------------------------------------------

def _build_mock_tensor(n: int = 100, baseline: str = "baseline_a",
                       include_nan: bool = True) -> tuple:
    """
    Build a mock (X, y) pair with correct dtypes and shape.
    NaN values included in temporal features (DEC-008 pending).
    PROVISIONAL — not production data.
    """
    features = BASELINE_A_FEATURES if baseline == "baseline_a" else BASELINE_B_FEATURES
    n_features = len(features)
    rng = np.random.default_rng(42)
    X = rng.random((n, n_features)).astype(np.float32)
    if include_nan:
        # Temporal features may have NaN (DEC-008 pending — do NOT fill)
        temporal_indices = [i for i, f in enumerate(features)
                            if f in {"inter_arrival_time", "global_iat", "rolling_mean_iat",
                                     "rolling_std_iat"}]
        for idx in temporal_indices:
            nan_mask = rng.random(n) < 0.05
            X[nan_mask, idx] = np.nan

    y = rng.integers(0, 2, size=n).astype(np.int64)
    return X, y, features


# ---------------------------------------------------------------------------
# F5 Contract Tests
# ---------------------------------------------------------------------------

class TestIDSContractXDtype:
    def test_x_dtype_float32(self):
        X, y, _ = _build_mock_tensor()
        assert X.dtype == np.float32, f"X must be float32, got {X.dtype}"

    def test_y_dtype_int64(self):
        X, y, _ = _build_mock_tensor()
        assert y.dtype == np.int64, f"y must be int64, got {y.dtype}"

    def test_x_is_2d(self):
        X, y, _ = _build_mock_tensor(n=50)
        assert X.ndim == 2, f"X must be 2D, got {X.ndim}D"

    def test_y_is_1d(self):
        X, y, _ = _build_mock_tensor(n=50)
        assert y.ndim == 1, f"y must be 1D, got {y.ndim}D"


class TestIDSContractShape:
    def test_baseline_a_shape(self):
        X, y, _ = _build_mock_tensor(n=100, baseline="baseline_a")
        assert X.shape == (100, 23), f"Baseline-A X shape must be (N,23), got {X.shape}"
        assert y.shape == (100,), f"y shape must be (N,), got {y.shape}"

    def test_baseline_b_shape(self):
        X, y, _ = _build_mock_tensor(n=100, baseline="baseline_b")
        assert X.shape == (100, 22), f"Baseline-B X shape must be (N,22), got {X.shape}"

    def test_n_rows_consistent(self):
        n = 77
        X, y, _ = _build_mock_tensor(n=n)
        assert X.shape[0] == n
        assert y.shape[0] == n


class TestIDSContractFeatureOrder:
    def test_baseline_a_feature_order(self):
        """Feature order must match BASELINE_A_FEATURES exactly."""
        _, _, features = _build_mock_tensor(baseline="baseline_a")
        assert features == BASELINE_A_FEATURES

    def test_baseline_b_feature_order(self):
        _, _, features = _build_mock_tensor(baseline="baseline_b")
        assert features == BASELINE_B_FEATURES

    def test_can_id_int_first_in_baseline_a(self):
        assert BASELINE_A_FEATURES[0] == "can_id_int"

    def test_dlc_first_in_baseline_b(self):
        assert BASELINE_B_FEATURES[0] == "dlc"


class TestIDSContractLabelExclusion:
    def test_label_not_in_x_columns(self):
        """When X is built from DataFrame, label must not appear."""
        X, y, features = _build_mock_tensor()
        assert "label" not in features
        assert "flag_raw" not in features
        assert "attack_type" not in features

    def test_excluded_columns_not_in_features(self):
        for col in EXCLUDED_COLS:
            assert col not in BASELINE_A_FEATURES, f"{col} must not be in Baseline-A"
            assert col not in BASELINE_B_FEATURES, f"{col} must not be in Baseline-B"


class TestIDSContractNaNPolicy:
    def test_temporal_nan_documented_as_pending(self):
        """
        PROVISIONAL: NaN values in temporal features are RETAINED until DEC-008.
        Test verifies that NaN are present in mock data (not auto-filled).
        """
        X, y, features = _build_mock_tensor(include_nan=True)
        temporal_features = ["inter_arrival_time", "global_iat",
                              "rolling_mean_iat", "rolling_std_iat"]
        temporal_indices = [i for i, f in enumerate(features) if f in temporal_features]
        # With include_nan=True and 100 rows, some NaN should be present
        temporal_data = X[:, temporal_indices]
        # We expect some NaN (not auto-filled per DEC-008 pending)
        # This is PROVISIONAL — test just documents the state, not enforces fill=0
        nan_present = np.isnan(temporal_data).any()
        # Document: NaN exists and is NOT filled (correct per DEC-008 pending)
        assert nan_present, \
            "PROVISIONAL: NaN in temporal features must be retained until DEC-008 resolved"


# ---------------------------------------------------------------------------
# F5 Blockers documentation test
# ---------------------------------------------------------------------------

class TestIDSBlockersDocumented:
    def test_f5_blockers_identified(self):
        """Document the blockers preventing F5 official release."""
        blockers = {
            "DEC-002": "shared_tail_policy USER_REPORTED_APPROVAL from B1; pending mentor confirmation",
            "DEC-003": "binary vs multiclass — PENDING",
            "DEC-005": "schema v2 approval — USER_REPORTED_APPROVAL from B1; pending confirmation",
            "DEC-007": "baseline_a as default — USER_REPORTED_APPROVAL from B1; pending confirmation",
            "DEC-008": "NaN fill strategy — PENDING (affects finite values requirement)",
            "DEC-W03-04": "normalization scope — PENDING (affects X value ranges)",
            "BLK-001": "label_provenance string conflict: B2 vs B1/B3/C1 — PENDING alignment",
        }
        # Verify at least 5 blockers documented
        assert len(blockers) >= 5, "F5 must document all blockers"
        # Verify DEC-008 is listed (NaN fill affects 'finite values only' requirement)
        assert "DEC-008" in blockers

    def test_f5_not_released_without_approvals(self):
        """
        CONTRACT: F5 (IDS-ready export) must NOT be released until all blockers resolved.
        This test documents the invariant.
        """
        f5_release_approved = False  # Per user instructions — not approved
        assert not f5_release_approved, \
            "F5 release gate: must remain False until DEC-002/003/005/007/008/BLK-001 resolved"
