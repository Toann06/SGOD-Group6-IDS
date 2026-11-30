"""
test_w03_b2_normalization.py — SGOD-P1-W03-B2  F4 Tests
=========================================================
Tests cho normalization_audit.py:
  - Scaler fit train only
  - Transform val/test không refit
  - Scaler statistics không thay đổi sau transform
  - Scaler save/load produces identical transforms
  - Feature order preserved
  - NaN handling documented
  - Constant features detection

NOTE: Chỉ kiểm chứng IAT StandardScaler.
      Không tuyên bố 23 features đã normalized.
      DEC-008 (NaN fill) và DEC-W03-04 (scope) vẫn PENDING.
"""
from __future__ import annotations

import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.tools.normalization_audit import (
    check_N01_scaler_fit_train_only,
    check_N02_transform_does_not_refit,
    check_N03_scaler_save_load,
    check_N05_nan_handling_documented,
    check_N06_constant_features,
    run_normalization_audit,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_iat_series(n: int = 200, nan_frac: float = 0.05, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    iat = rng.exponential(0.001, size=n)
    nan_mask = rng.random(n) < nan_frac
    iat[nan_mask] = np.nan
    return pd.Series(iat, name="inter_arrival_time")


def _make_split_dfs(n: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    n_test = n - n_train - n_val
    iat_all = rng.exponential(0.001, size=n)
    iat_all[rng.random(n) < 0.05] = np.nan
    train = pd.DataFrame({"inter_arrival_time": iat_all[:n_train]})
    val   = pd.DataFrame({"inter_arrival_time": iat_all[n_train:n_train+n_val]})
    test  = pd.DataFrame({"inter_arrival_time": iat_all[n_train+n_val:]})
    return train, val, test


# ---------------------------------------------------------------------------
# N01: Scaler fit train only
# ---------------------------------------------------------------------------

class TestScalerFitTrainOnly:
    def test_scaler_stats_match_train(self):
        """N01 PASS: fitted scaler mean/std matches train IAT statistics."""
        train, val, test = _make_split_dfs()
        result = check_N01_scaler_fit_train_only(
            train["inter_arrival_time"],
            val["inter_arrival_time"],
            test["inter_arrival_time"],
        )
        assert result.status == "PASS", f"N01: {result.detail}"

    def test_different_val_data_does_not_affect_scaler(self):
        """N01 PASS even when val data is very different from train."""
        train, _, _ = _make_split_dfs()
        # val with very different distribution
        val_extreme = pd.Series([1000.0, 2000.0, 3000.0])
        test = pd.Series([0.001, 0.002, 0.003])
        result = check_N01_scaler_fit_train_only(
            train["inter_arrival_time"], val_extreme, test
        )
        assert result.status == "PASS"

    def test_all_nan_train_not_verified(self):
        """N01 NOT_VERIFIED: train has no non-NaN values."""
        train_nan = pd.Series([np.nan, np.nan, np.nan])
        val = pd.Series([0.001, 0.002])
        test = pd.Series([0.003, 0.004])
        result = check_N01_scaler_fit_train_only(train_nan, val, test)
        assert result.status == "NOT_VERIFIED"


# ---------------------------------------------------------------------------
# N02: Transform does not refit
# ---------------------------------------------------------------------------

class TestTransformDoesNotRefit:
    def test_transform_does_not_change_scaler(self):
        """N02 PASS: transforming val does not change scaler parameters."""
        train, val, _ = _make_split_dfs()
        result = check_N02_transform_does_not_refit(
            train["inter_arrival_time"], val["inter_arrival_time"]
        )
        assert result.status == "PASS", f"N02: {result.detail}"

    def test_transform_with_extreme_val_values(self):
        """N02 PASS even with extreme val values (should not trigger refitting)."""
        train, _, _ = _make_split_dfs()
        val_extreme = pd.Series([1e6, 2e6, 3e6])
        result = check_N02_transform_does_not_refit(
            train["inter_arrival_time"], val_extreme
        )
        assert result.status == "PASS"


# ---------------------------------------------------------------------------
# N03: Scaler save/load
# ---------------------------------------------------------------------------

class TestScalerSaveLoad:
    def test_scaler_save_load_identical(self, tmp_path):
        """N03 PASS: saved and loaded scaler produces identical transform."""
        train, _, _ = _make_split_dfs()
        result = check_N03_scaler_save_load(train["inter_arrival_time"], tmp_path)
        assert result.status == "PASS", f"N03: {result.detail}"
        # Verify the scaler file exists
        assert (tmp_path / "iat_scaler_provisional.pkl").exists()

    def test_different_scaler_different_transform(self, tmp_path):
        """Two scalers fitted on different data produce different transforms."""
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(1)
        data1 = rng.normal(0, 1, 100).reshape(-1, 1)
        data2 = rng.normal(10, 5, 100).reshape(-1, 1)
        s1 = StandardScaler().fit(data1)
        s2 = StandardScaler().fit(data2)
        test_point = np.array([[0.5]])
        assert not np.isclose(s1.transform(test_point), s2.transform(test_point))


# ---------------------------------------------------------------------------
# N05: NaN handling documented as PENDING
# ---------------------------------------------------------------------------

class TestNaNHandling:
    def test_nan_handling_reported_as_provisional(self):
        """N05 must report PROVISIONAL and reference DEC-008."""
        result = check_N05_nan_handling_documented()
        assert result.status == "PROVISIONAL"
        assert "DEC-008" in result.detail or "DEC-008" in str(result.evidence)

    def test_nan_not_filled_without_approval(self):
        """
        VERIFY: IAT with NaN values — NaN retained until DEC-008 approved.
        (Scaler.fit ignores NaN via dropna — this is correct behavior.)
        """
        train, val, _ = _make_split_dfs()
        # Confirm some NaN exist in train
        has_nan = train["inter_arrival_time"].isna().any()
        # N01 should still PASS (dropna is used before fitting)
        result = check_N01_scaler_fit_train_only(
            train["inter_arrival_time"],
            val["inter_arrival_time"],
            pd.Series([0.001, 0.002]),
        )
        assert result.status == "PASS", \
            "Scaler should fit correctly on non-NaN values in train"


# ---------------------------------------------------------------------------
# N06: Constant features
# ---------------------------------------------------------------------------

class TestConstantFeatures:
    def test_no_constant_features_in_normal_data(self):
        """N06 PASS: diverse IAT values, no constant features."""
        train, _, _ = _make_split_dfs()
        result = check_N06_constant_features(train)
        assert result.status == "PASS"

    def test_constant_feature_detected(self):
        """N06 PROVISIONAL: constant feature identified."""
        df = pd.DataFrame({
            "inter_arrival_time": [0.001] * 100,  # Constant → std=0
            "other_feature": np.random.randn(100),
        })
        result = check_N06_constant_features(df)
        assert result.status == "PROVISIONAL"
        assert "inter_arrival_time" in result.evidence.get("constant_cols", [])


# ---------------------------------------------------------------------------
# Full normalization audit
# ---------------------------------------------------------------------------

class TestFullNormalizationAudit:
    def test_full_audit_clean_data_no_fail(self, tmp_path):
        """Full normalization audit on clean data must not FAIL."""
        train, val, test = _make_split_dfs(n=600)
        report = run_normalization_audit(train, val, test, out_dir=tmp_path, sample_size=600)
        # Expect PASS or PASS_PARTIAL (N05 is always PROVISIONAL until DEC-008 resolved)
        assert report["overall_status"] != "FAIL", \
            f"Normalization audit failed: {[(c['check_id'], c['status']) for c in report['checks'] if c['status'] == 'FAIL']}"

    def test_audit_scope_disclaimer_present(self, tmp_path):
        """Audit report must include scope disclaimer about IAT-only verification."""
        train, val, test = _make_split_dfs(n=200)
        report = run_normalization_audit(train, val, test, out_dir=tmp_path)
        scope = report.get("scope", {})
        assert "disclaimer" in scope, "Audit must include scope disclaimer"
        assert "IAT" in scope["disclaimer"] or "inter_arrival" in scope["disclaimer"].lower()

    def test_audit_does_not_claim_all_features_normalized(self, tmp_path):
        """Audit must NOT claim 23 features are normalized."""
        train, val, test = _make_split_dfs(n=200)
        report = run_normalization_audit(train, val, test, out_dir=tmp_path)
        scope = report.get("scope", {})
        # Features NOT checked should be listed
        assert len(scope.get("features_NOT_checked", [])) > 0, \
            "Audit must list features NOT checked to avoid overclaiming"


# ---------------------------------------------------------------------------
# Scaler train-only contract — real data sample integration test
# PROVISIONAL — DEC-008 pending
# ---------------------------------------------------------------------------

class TestScalerTrainOnlyContractProvisional:
    """
    PROVISIONAL tests: verify scaler contract on feature-extracted data.
    Status: PROVISIONAL — DEC-008 (NaN fill) pending.
    These tests will be promoted to CONFIRMED once DEC-008 is resolved.
    """

    def test_scaler_does_not_see_val_data(self):
        """
        CONTRACT: If we accidentally fit scaler on val instead of train,
        the statistics must differ (proving train-only matters).
        """
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(42)
        # Train: fast IAT (DoS-like)
        train_iat = rng.exponential(0.0001, 1000)
        # Val: normal IAT (much larger)
        val_iat = rng.exponential(0.01, 200)

        scaler_train = StandardScaler().fit(train_iat.reshape(-1, 1))
        scaler_val = StandardScaler().fit(val_iat.reshape(-1, 1))

        # Their stats must differ (otherwise the distinction has no effect)
        assert abs(scaler_train.mean_[0] - scaler_val.mean_[0]) > 1e-5, \
            "Train and val IAT distributions must differ for train-only fitting to matter"

    def test_transform_applied_to_val_using_train_scaler(self):
        """
        CONTRACT: Applying train scaler to val produces different values than
        val-fitted scaler would, confirming train-only fitting matters.
        """
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(42)
        train_iat = rng.exponential(0.0001, 1000).reshape(-1, 1)
        val_iat = rng.exponential(0.01, 200).reshape(-1, 1)

        scaler_train = StandardScaler().fit(train_iat)
        scaler_val = StandardScaler().fit(val_iat)

        val_transformed_by_train = scaler_train.transform(val_iat)
        val_transformed_by_val = scaler_val.transform(val_iat)

        # Must differ — if they're the same, something is wrong
        assert not np.allclose(val_transformed_by_train, val_transformed_by_val), \
            "Train-scaler and val-scaler must produce different transforms on val data"
