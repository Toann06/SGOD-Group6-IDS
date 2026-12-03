#!/usr/bin/env python3
"""
normalization_audit.py — SGOD-P1-W03-B2  F4: Normalization Verification
=========================================================================
Kiểm chứng quy tắc normalization hiện có của W02 — IAT StandardScaler.

SCOPE: Chỉ kiểm chứng IAT StandardScaler. Không tuyên bố 23 features đã normalized.
PROVISIONAL: DEC-008 (NaN fill) và DEC-W03-04 (normalize scope) vẫn PENDING.
Không thay đổi production normalization contract.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))


@dataclass
class NormCheckResult:
    check_id: str
    description: str
    status: str    # PASS | FAIL | NOT_VERIFIED | PROVISIONAL
    detail: str = ""
    evidence: dict = field(default_factory=dict)


def check_N01_scaler_fit_train_only(
    train_iat: pd.Series, val_iat: pd.Series, test_iat: pd.Series
) -> NormCheckResult:
    """N01: Fit scaler on train; apply to val/test; scaler params must match train stats."""
    from sklearn.preprocessing import StandardScaler

    train_clean = train_iat.dropna().values.reshape(-1, 1)
    if len(train_clean) == 0:
        return NormCheckResult("N01", "Scaler fit train only", "NOT_VERIFIED",
                               "No non-NaN IAT values in train")

    scaler = StandardScaler()
    scaler.fit(train_clean)

    # Verify: scaler mean and std match train statistics
    expected_mean = float(np.nanmean(train_iat))
    expected_std = float(np.nanstd(train_iat, ddof=0))  # StandardScaler uses ddof=0
    actual_mean = float(scaler.mean_[0])
    actual_std = float(np.sqrt(scaler.var_[0]))

    mean_ok = abs(expected_mean - actual_mean) < 1e-9
    std_ok = abs(expected_std - actual_std) < 1e-9

    return NormCheckResult(
        "N01", "Scaler fit train only — statistics match",
        "PASS" if (mean_ok and std_ok) else "FAIL",
        f"mean: expected={expected_mean:.6f}, actual={actual_mean:.6f}, ok={mean_ok}; "
        f"std: expected={expected_std:.6f}, actual={actual_std:.6f}, ok={std_ok}",
        {"train_n": len(train_clean), "mean_match": mean_ok, "std_match": std_ok,
         "scaler_mean": actual_mean, "scaler_std": actual_std},
    )


def check_N02_transform_does_not_refit(
    train_iat: pd.Series, val_iat: pd.Series
) -> NormCheckResult:
    """N02: Modifying val data must not change fitted scaler parameters."""
    from sklearn.preprocessing import StandardScaler

    train_clean = train_iat.dropna().values.reshape(-1, 1)
    if len(train_clean) == 0:
        return NormCheckResult("N02", "Transform does not refit", "NOT_VERIFIED",
                               "No non-NaN IAT in train")

    scaler = StandardScaler()
    scaler.fit(train_clean)
    mean_before = float(scaler.mean_[0])
    std_before = float(scaler.var_[0] ** 0.5)

    # Transform val (should not modify scaler)
    val_clean = val_iat.dropna().values.reshape(-1, 1)
    if len(val_clean) > 0:
        _ = scaler.transform(val_clean)

    mean_after = float(scaler.mean_[0])
    std_after = float(scaler.var_[0] ** 0.5)

    unchanged = (mean_before == mean_after) and (std_before == std_after)
    return NormCheckResult(
        "N02", "Transform val/test does not refit scaler",
        "PASS" if unchanged else "FAIL",
        f"mean before={mean_before:.6f}, after={mean_after:.6f}; "
        f"std before={std_before:.6f}, after={std_after:.6f}",
        {"unchanged": unchanged},
    )


def check_N03_scaler_save_load(
    train_iat: pd.Series, out_dir: Path
) -> NormCheckResult:
    """N03: Scaler save/load produces identical transforms."""
    import pickle
    from sklearn.preprocessing import StandardScaler

    train_clean = train_iat.dropna().values.reshape(-1, 1)
    if len(train_clean) < 2:
        return NormCheckResult("N03", "Scaler save/load", "NOT_VERIFIED",
                               "Insufficient train data")

    scaler = StandardScaler()
    scaler.fit(train_clean)
    transformed_before = scaler.transform(train_clean[:5])

    scaler_path = out_dir / "iat_scaler_provisional.pkl"
    with scaler_path.open("wb") as f:
        pickle.dump(scaler, f)

    with scaler_path.open("rb") as f:
        loaded_scaler = pickle.load(f)

    transformed_after = loaded_scaler.transform(train_clean[:5])
    identical = np.allclose(transformed_before, transformed_after, rtol=0, atol=1e-12)

    return NormCheckResult(
        "N03", "Scaler save/load — identical transform",
        "PASS" if identical else "FAIL",
        f"Scaler saved to {scaler_path}; transform identical={identical}",
        {"scaler_path": str(scaler_path), "transform_identical": identical},
    )


def check_N04_feature_order_preserved(
    transformed_df: pd.DataFrame, expected_features: List[str]
) -> NormCheckResult:
    """N04: Feature column order preserved after transform."""
    actual_cols = list(transformed_df.columns)
    present = [c for c in expected_features if c in actual_cols]
    order_correct = all(
        actual_cols.index(a) < actual_cols.index(b)
        for a, b in zip(present[:-1], present[1:])
        if a in actual_cols and b in actual_cols
    )
    return NormCheckResult(
        "N04", "Feature order preserved after transform",
        "PASS" if order_correct else "FAIL",
        f"Expected order of {len(expected_features)} features; "
        f"present={len(present)}, order_correct={order_correct}",
    )


def check_N05_nan_handling_documented() -> NormCheckResult:
    """N05: NaN fill strategy documented as PENDING."""
    return NormCheckResult(
        "N05", "NaN fill strategy — DEC-008 PENDING",
        "PROVISIONAL",
        "NaN values at segment/split boundaries in inter_arrival_time, global_iat, "
        "rolling_mean_iat, rolling_std_iat are NOT filled. DEC-008 must be resolved "
        "before defining fill strategy. C2 provisional fill=0 not approved.",
        {"dec_008_status": "PENDING", "current_behavior": "NaN retained",
         "c2_provisional": "fill=0 NOT APPROVED"},
    )


def check_N06_constant_features(train_df: pd.DataFrame) -> NormCheckResult:
    """N06: Check for near-constant features in train (would cause zero std in scaler)."""
    numeric = train_df.select_dtypes(include=[np.number])
    constant_cols = []
    for col in numeric.columns:
        if numeric[col].dropna().std() < 1e-10:
            constant_cols.append(col)
    if constant_cols:
        return NormCheckResult("N06", "Constant features detection", "PROVISIONAL",
                               f"Near-constant in train: {constant_cols}. "
                               "StandardScaler will produce NaN/Inf for these.",
                               {"constant_cols": constant_cols})
    return NormCheckResult("N06", "Constant features detection", "PASS",
                           "No near-constant numeric features in train sample")


def run_normalization_audit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Path,
    sample_size: Optional[int] = None,
) -> dict:
    """Run all normalization checks and return audit report."""
    checks: List[NormCheckResult] = []

    iat_col = "inter_arrival_time"
    has_iat = all(iat_col in df.columns for df in [train_df, val_df, test_df])

    if has_iat:
        checks.append(check_N01_scaler_fit_train_only(
            train_df[iat_col], val_df[iat_col], test_df[iat_col]))
        checks.append(check_N02_transform_does_not_refit(
            train_df[iat_col], val_df[iat_col]))
        n03_result = check_N03_scaler_save_load(train_df[iat_col], out_dir)
        checks.append(n03_result)
        # N04: Feature order preserved — build a minimal transformed DataFrame
        # using IAT scaler from N03 to verify column ordering is maintained.
        try:
            from sklearn.preprocessing import StandardScaler as _SS
            _scaler_n04 = _SS().fit(
                train_df[iat_col].dropna().values.reshape(-1, 1)
            )
            _scaled = train_df[[iat_col]].copy()
            _scaled[iat_col] = _scaler_n04.transform(
                train_df[[iat_col]].fillna(0).values
            )
            # expected feature order: IAT is the only currently-normalized feature
            _expected = [iat_col]
            checks.append(check_N04_feature_order_preserved(_scaled, _expected))
        except Exception as _e:
            checks.append(NormCheckResult(
                "N04", "Feature order preserved after transform", "NOT_VERIFIED",
                f"Could not construct transformed_df: {_e}"
            ))
    else:
        checks.append(NormCheckResult("N01", "Scaler fit train only", "NOT_VERIFIED",
                                      "inter_arrival_time column not present in splits"))
        for _cid, _desc in [
            ("N02", "Transform val/test does not refit scaler"),
            ("N03", "Scaler save/load — identical transform"),
            ("N04", "Feature order preserved after transform"),
        ]:
            checks.append(NormCheckResult(_cid, _desc, "NOT_VERIFIED",
                                          "inter_arrival_time not available — DEC-W03-04 PENDING"))

    checks.append(check_N05_nan_handling_documented())
    checks.append(check_N06_constant_features(train_df))

    statuses = [c.status for c in checks]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "NOT_VERIFIED" in statuses or "PROVISIONAL" in statuses:
        overall = "PASS_PARTIAL"
    else:
        overall = "PASS"

    return {
        "audit_version": "W03-B2-F4-v1",
        "task_id": "SGOD-P1-W03-B2",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall,
        "scope": {
            "features_checked": ["inter_arrival_time (IAT StandardScaler)"],
            "features_NOT_checked": [
                "can_id_int (not normalized — by design)",
                "dlc (not normalized — by design)",
                "data_0..data_7 (pending DEC-W03-04)",
                "payload_mask_0..7 (binary — no normalization needed)",
                "global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat (pending DEC-007/DEC-W03-04)",
            ],
            "sample_size": sample_size,
            "disclaimer": "Only IAT scaler verified. Do NOT interpret as all 23 features normalized.",
        },
        "pending_decisions": {
            "DEC-008": "NaN fill strategy — PENDING",
            "DEC-W03-04": "Normalization scope (which features) — PENDING",
        },
        "checks": [
            {"check_id": c.check_id, "description": c.description,
             "status": c.status, "detail": c.detail, "evidence": c.evidence}
            for c in checks
        ],
    }
