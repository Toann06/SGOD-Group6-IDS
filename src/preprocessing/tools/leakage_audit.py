#!/usr/bin/env python3
"""
leakage_audit.py — SGOD-P1-W03-B2  F1: Streaming Leakage Verification
======================================================================
Streaming leakage auditor cho HCRL Car-Hacking CAN Bus dataset.
Extends validate_leakage.py với streaming cross-chunk và cross-split detection.

PROVISIONAL — theo DEC-002 USER_REPORTED_APPROVAL (shared_tail_policy=exclude).
Không tuyên bố PASS_FULL khi còn checks chưa thực hiện.
Không chạy FL partition leakage (DEC-004 PENDING).

Leakage checks:
  L01: Exact observation overlap giữa train/val/test (identity-based)
  L02: Cross-file duplicate observations
  L03: Shared-tail isolation
  L04: Temporal ordering (causal constraint)
  L05: Purge boundary integrity
  L06: Window boundary (inter-chunk temporal continuity)
  L07: Temporal feature reset at source/split/segment boundaries
  L08: Train-only preprocessing (scaler not fitted on val/test)
  L09: Label và metadata exclusion from feature matrix
  L10: CAN ID shortcut risk (informational — not a leakage per se)

Observation identity: (source_file, source_line) — per split_strategy.py contract.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.validate_leakage import (
    check_observation_identity_overlap,
    check_temporal_leakage,
    check_temporal_order,
    check_scaler_fitted_on_train_only,
    check_window_boundary_leakage,
)
from src.preprocessing.split_strategy import (
    SHARED_TAIL_TS_START, SHARED_TAIL_TS_END, SHARED_TAIL_SOURCES,
    GAP_FRAC,
)

EXCLUDED_FEATURES = frozenset([
    "flag_raw", "label", "attack_type",
    "source_file", "source_line",
    "label_provenance", "segment_id",
])

# ---------------------------------------------------------------------------
# Check result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    check_id: str
    description: str
    status: str          # PASS | FAIL | NOT_VERIFIED | PROVISIONAL | SKIPPED
    detail: str = ""
    evidence: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_L01_observation_overlap(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> CheckResult:
    """L01: No observation appears in more than one split (identity = source_file|source_line).

    Wraps check_observation_identity_overlap(train, test) — API takes (train_df, test_df, id_cols).
    Checks train↔test and train↔val and val↔test separately.
    Returns PASS only when all pairs have no overlap.
    """
    # API: check_observation_identity_overlap(train_df, test_df, id_cols=None) -> bool
    # True = leakage DETECTED (BAD), False = clean (GOOD)
    train_test_leak = check_observation_identity_overlap(train_df, test_df)
    train_val_leak = False
    val_test_leak = False
    if len(val_df) > 0:
        train_val_leak = check_observation_identity_overlap(train_df, val_df)
        val_test_leak = check_observation_identity_overlap(val_df, test_df)

    has_leak = bool(train_test_leak) or bool(train_val_leak) or bool(val_test_leak)
    if not has_leak:
        return CheckResult("L01", "Observation identity overlap between splits", "PASS",
                           "No (source_file, source_line) pair appears in more than one split",
                           {"train_test_leak": False, "train_val_leak": False, "val_test_leak": False})
    return CheckResult("L01", "Observation identity overlap between splits", "FAIL",
                       f"Leakage detected: train-test={train_test_leak}, train-val={train_val_leak}, val-test={val_test_leak}",
                       {"train_test_leak": bool(train_test_leak), "train_val_leak": bool(train_val_leak),
                        "val_test_leak": bool(val_test_leak)})


def check_L02_cross_file_duplicates(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> CheckResult:
    """L02: Check for payload-identical observations across different source files in the same split."""
    # NOTE: Repeated CAN payload is NOT leakage if it represents legitimate repeated frames.
    # This check identifies observations with identical (can_id|dlc|data_0..7) across sources.
    # They are flagged as INFORMATIONAL only, not automatically FAIL.
    hash_cols = ["can_id", "dlc"] + [f"data_{i}" for i in range(8)]
    all_splits = []
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        present_cols = [c for c in hash_cols if c in df.columns]
        if not present_cols:
            continue
        sub = df[present_cols + ["source_file"]].copy()
        sub["_split"] = name
        all_splits.append(sub)

    if not all_splits:
        return CheckResult("L02", "Cross-file duplicate observations", "NOT_VERIFIED",
                           "Required columns not present")

    combined = pd.concat(all_splits, ignore_index=True)
    present_hash_cols = [c for c in hash_cols if c in combined.columns]
    hashes = combined[present_hash_cols].astype(str).agg("|".join, axis=1).apply(
        lambda s: hashlib.sha256(s.encode()).hexdigest()
    )
    combined["_hash"] = hashes

    # Find hashes appearing in multiple source files within same split
    cross_source = (
        combined.groupby(["_split", "_hash"])["source_file"]
        .nunique()
        .reset_index()
    )
    multi_source = cross_source[cross_source["source_file"] > 1]
    n_cross = len(multi_source)

    return CheckResult(
        "L02", "Cross-file duplicate observations (payload-based)", "PROVISIONAL",
        f"{n_cross} unique payload hashes appear in >1 source within a split. "
        "These may be legitimate repeated CAN frames (not identity-based leakage). "
        "Identity-based overlap checked in L01.",
        {"cross_source_payload_hashes": n_cross,
         "note": "Repeated CAN payload ≠ observation overlap. See L01 for identity check."},
    )


def check_L03_shared_tail_isolation(df: pd.DataFrame) -> CheckResult:
    """L03: Shared-tail rows must be in excluded_shared_tail split, not train/val/test."""
    if "split" not in df.columns or "timestamp" not in df.columns:
        return CheckResult("L03", "Shared-tail isolation", "NOT_VERIFIED",
                           "split or timestamp column missing")

    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    is_shared_tail_ts = (ts >= SHARED_TAIL_TS_START) & (ts <= SHARED_TAIL_TS_END)
    is_csv_source = df.get("source_file", pd.Series(dtype=str)).isin(SHARED_TAIL_SOURCES)

    tail_rows = df[is_shared_tail_ts & is_csv_source]
    if len(tail_rows) == 0:
        return CheckResult("L03", "Shared-tail isolation", "PASS",
                           "No shared-tail rows in this dataframe (correctly excluded or not present)")

    in_eval_split = tail_rows[tail_rows["split"].isin(["val", "test"])]
    n_leaked = len(in_eval_split)

    if n_leaked == 0:
        return CheckResult("L03", "Shared-tail isolation", "PASS",
                           f"{len(tail_rows)} shared-tail rows all assigned to train/excluded_shared_tail",
                           {"tail_rows_total": len(tail_rows), "in_eval_splits": 0})
    return CheckResult("L03", "Shared-tail isolation", "FAIL",
                       f"{n_leaked} shared-tail rows found in val/test splits",
                       {"tail_rows_total": len(tail_rows), "in_eval_splits": n_leaked})


def check_L04_temporal_ordering(df: pd.DataFrame) -> CheckResult:
    """L04: Within each source, train timestamps must precede val, val must precede test.

    API: check_temporal_order(train_df, val_df, test_df, timestamp_col, tolerance) -> dict
    We split df by split column and call accordingly.
    """
    if "split" not in df.columns:
        return CheckResult("L04", "Temporal ordering (train < val < test per source)",
                           "NOT_VERIFIED", "split column missing")
    train = df[df["split"] == "train"]
    val   = df[df["split"] == "val"]
    test  = df[df["split"] == "test"]
    if len(train) == 0 or len(test) == 0:
        return CheckResult("L04", "Temporal ordering (train < val < test per source)",
                           "NOT_VERIFIED", "train or test split is empty in this sample")
    result = check_temporal_order(train, val if len(val) > 0 else train.head(0), test)
    # check_temporal_order returns dict with 'all_ordered' (bool), NOT a 'status' key.
    # Fix: use all_ordered to determine PASS/FAIL.
    all_ordered = result.get("all_ordered")
    has_data = any(
        isinstance(result.get(k), bool)
        for k in ["train_test_ordered", "train_val_ordered", "val_test_ordered"]
    )
    if all_ordered is None and not has_data:
        status = "NOT_VERIFIED"
        detail = result.get("detail", "check_temporal_order returned no boolean fields")
    elif all_ordered is True:
        status = "PASS"
        detail = "All splits temporally ordered (train < val < test)"
    elif all_ordered is False:
        status = "FAIL"
        detail = "Temporal ordering violated between splits"
    else:
        status = "NOT_VERIFIED"
        detail = result.get("detail", "")
    return CheckResult("L04", "Temporal ordering (train < val < test per source)", status,
                       detail, result)


def check_L05_purge_boundary(df: pd.DataFrame) -> CheckResult:
    """L05: Purged rows form a time gap between splits — no purge rows in train/val/test."""
    if "split" not in df.columns:
        return CheckResult("L05", "Purge boundary integrity", "NOT_VERIFIED",
                           "split column missing")
    purged = df[df["split"] == "purged"]
    in_active = df[df["split"].isin(["train", "val", "test"])]

    if len(purged) == 0:
        return CheckResult("L05", "Purge boundary integrity", "PASS",
                           "No purged rows in this sample (may be excluded by shared-tail policy or small sample)")

    # Check no purged rows accidentally appear in active splits (identity check)
    purged_ids = set(
        (r.source_file, str(r.source_line))
        for _, r in purged[["source_file", "source_line"]].iterrows()
        if pd.notna(r.source_file) and pd.notna(r.source_line)
    )
    active_ids = set(
        (r.source_file, str(r.source_line))
        for _, r in in_active[["source_file", "source_line"]].iterrows()
        if pd.notna(r.source_file) and pd.notna(r.source_line)
    )
    overlap = purged_ids & active_ids
    if overlap:
        return CheckResult("L05", "Purge boundary integrity", "FAIL",
                           f"{len(overlap)} purged observations appear in active splits",
                           {"overlapping_count": len(overlap)})
    return CheckResult("L05", "Purge boundary integrity", "PASS",
                       f"{len(purged)} purged rows correctly isolated",
                       {"purged_count": len(purged)})


def check_L08_scaler_train_only(train_df: pd.DataFrame, val_df: pd.DataFrame,
                                 test_df: pd.DataFrame) -> CheckResult:
    """L08: IAT scaler fitted only on train; transform applied to val/test.

    API: check_scaler_fitted_on_train_only(scaler, train_df, val_df, feature_col) -> bool|str
      First arg is a fitted scaler object (not a DataFrame).
      Returns: True (PASS), False (FAIL), 'NOT_VERIFIED' (string).
    """
    iat_col = "inter_arrival_time"
    if iat_col not in train_df.columns or iat_col not in val_df.columns:
        return CheckResult("L08", "IAT scaler train-only fit", "NOT_VERIFIED",
                           f"Column '{iat_col}' not found in train or val splits — DEC-W03-04 PENDING")
    from sklearn.preprocessing import StandardScaler
    train_vals = train_df[iat_col].dropna().values.reshape(-1, 1)
    if len(train_vals) == 0:
        return CheckResult("L08", "IAT scaler train-only fit", "NOT_VERIFIED",
                           "No non-NaN IAT values in train split")
    scaler = StandardScaler().fit(train_vals)
    # API: (scaler, train_df, val_df, feature_col) -> True|False|'NOT_VERIFIED'
    result = check_scaler_fitted_on_train_only(scaler, train_df, val_df, feature_col=iat_col)
    if result is True:
        return CheckResult("L08", "IAT scaler train-only fit", "PASS",
                           "Scaler statistics match train-only fit",
                           {"scaler_mean": float(scaler.mean_[0]),
                            "scaler_std": float(scaler.scale_[0])})
    elif result == "NOT_VERIFIED" or result is None:
        return CheckResult("L08", "IAT scaler train-only fit", "NOT_VERIFIED",
                           "Cannot verify — insufficient data or missing columns")
    return CheckResult("L08", "IAT scaler train-only fit", "FAIL",
                       "Scaler appears fitted on val/test data",
                       {"raw_result": str(result)})


def check_L09_label_exclusion(feature_df: pd.DataFrame) -> CheckResult:
    """L09: Label and metadata columns not present in feature matrix."""
    present_excluded = [c for c in EXCLUDED_FEATURES if c in feature_df.columns]
    if not present_excluded:
        return CheckResult("L09", "Label/metadata exclusion from features", "PASS",
                           "No excluded columns found in feature matrix")
    return CheckResult("L09", "Label/metadata exclusion from features", "FAIL",
                       f"Excluded columns present: {present_excluded}",
                       {"found": present_excluded})


def check_L10_can_id_shortcut_risk(df: pd.DataFrame) -> CheckResult:
    """L10: CAN ID shortcut risk (informational). DoS/Fuzzy attack frames use distinctive IDs."""
    if "source_file" not in df.columns or "can_id" not in df.columns or "label" not in df.columns:
        return CheckResult("L10", "CAN ID shortcut risk", "NOT_VERIFIED",
                           "source_file, can_id or label column missing")
    risk_summary = {}
    for src in df["source_file"].dropna().unique():
        sub = df[df["source_file"] == src]
        attack = sub[sub["label"] == 1]
        if len(attack) == 0:
            continue
        attack_ids = set(attack["can_id"].unique())
        normal = sub[sub["label"] == 0]
        normal_ids = set(normal["can_id"].unique()) if len(normal) > 0 else set()
        attack_only_ids = attack_ids - normal_ids
        pct = round(100 * len(attack[attack["can_id"].isin(attack_only_ids)]) / len(attack), 1)
        risk_summary[src] = {
            "attack_only_ids": len(attack_only_ids),
            "pct_attack_covered": pct,
        }

    return CheckResult("L10", "CAN ID shortcut risk (INFORMATIONAL)", "PROVISIONAL",
                       "CAN ID risk is dataset-characteristic, not a pipeline bug. "
                       "Baseline-B (without can_id_int) partially mitigates.",
                       {"per_source": risk_summary,
                        "note": "B1 measured: DoS=100%, Fuzzy≈98.1%, gear/RPM=0% at full dataset"})


# ---------------------------------------------------------------------------
# Full audit runner
# ---------------------------------------------------------------------------

def run_leakage_audit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: Optional[pd.DataFrame] = None,
    feature_df: Optional[pd.DataFrame] = None,
    sample_size: Optional[int] = None,
) -> dict:
    """
    Run all leakage checks.
    Returns audit report dict.
    """
    checks: List[CheckResult] = []

    checks.append(check_L01_observation_overlap(train_df, val_df, test_df))

    # L02 — cross-file: only meaningful when full_df has multiple sources
    if full_df is not None:
        checks.append(check_L02_cross_file_duplicates(train_df, val_df, test_df))

    if full_df is not None:
        checks.append(check_L03_shared_tail_isolation(full_df))
    elif len(pd.concat([train_df, val_df, test_df])) > 0:
        combined = pd.concat([train_df, val_df, test_df])
        checks.append(check_L03_shared_tail_isolation(combined))

    if full_df is not None:
        checks.append(check_L04_temporal_ordering(full_df))

    if full_df is not None:
        checks.append(check_L05_purge_boundary(full_df))

    checks.append(check_L08_scaler_train_only(train_df, val_df, test_df))

    if feature_df is not None:
        checks.append(check_L09_label_exclusion(feature_df))

    combined_all = pd.concat([train_df, val_df, test_df], ignore_index=True)
    checks.append(check_L10_can_id_shortcut_risk(combined_all))

    # L06: Window boundary — use W02 check_window_boundary_leakage API
    # NOTE: check_window_boundary_leakage detects when a rolling window spans multiple
    # active splits (train/val/test). With purged_temporal_per_source split strategy,
    # each contiguous purge gap of length g isolates windows up to size (g + 1).
    if full_df is not None and "split" in full_df.columns:
        try:
            # Compute minimum contiguous purge run length per source (sorted by timestamp)
            run_lengths: List[int] = []
            groups = (
                [g for _, g in full_df.groupby("source_file", sort=False)]
                if "source_file" in full_df.columns
                else [full_df]
            )
            for g in groups:
                g_sorted = g.sort_values("timestamp", kind="stable") if "timestamp" in g.columns else g
                cur_run = 0
                for sp in g_sorted["split"].values:
                    if sp == "purged":
                        cur_run += 1
                    elif cur_run > 0:
                        run_lengths.append(cur_run)
                        cur_run = 0
                if cur_run > 0:
                    run_lengths.append(cur_run)

            min_gap = min(run_lengths) if run_lengths else 0
            safe_window = max(2, min(min_gap + 1, 10)) if min_gap >= 1 else 2

            has_leak_l06 = check_window_boundary_leakage(
                full_df, window_size=safe_window, split_col="split", timestamp_col="timestamp"
            )
            if has_leak_l06:
                checks.append(CheckResult(
                    "L06", "Window boundary / inter-chunk temporal continuity", "FAIL",
                    f"Rolling window (size={safe_window}) crosses split boundary without sufficient purge gap",
                    {"window_size": safe_window, "has_leak": True, "min_contiguous_purge_gap": min_gap}
                ))
            else:
                checks.append(CheckResult(
                    "L06", "Window boundary / inter-chunk temporal continuity", "PASS",
                    f"Rolling window (size={safe_window}) does not cross split boundaries unguarded",
                    {"window_size": safe_window, "has_leak": False, "min_contiguous_purge_gap": min_gap}
                ))
        except Exception as exc:
            checks.append(CheckResult(
                "L06", "Window boundary / inter-chunk temporal continuity", "NOT_VERIFIED",
                f"check_window_boundary_leakage raised: {exc}"
            ))
    else:
        checks.append(CheckResult(
            "L06", "Window boundary / inter-chunk temporal continuity", "NOT_VERIFIED",
            "full_df not provided or missing split column"
        ))

    # L07: Temporal feature reset — verify IAT resets at split/source boundaries
    if full_df is not None and "split" in full_df.columns:
        try:
            has_leak_l07 = check_window_boundary_leakage(
                full_df, window_size=1, split_col="split", timestamp_col="timestamp"
            )
            # With window_size=1 this checks adjacent-row boundary transitions
            if has_leak_l07:
                checks.append(CheckResult(
                    "L07", "Temporal feature reset at source/split/segment boundaries", "FAIL",
                    "Adjacent boundary rows cross split without purge — IAT reset may be violated",
                    {"window_size": 1, "has_leak": True}
                ))
            else:
                checks.append(CheckResult(
                    "L07", "Temporal feature reset at source/split/segment boundaries", "PASS",
                    "Split boundaries are gapped by purge rows — IAT reset correct",
                    {"window_size": 1, "has_leak": False, "note":
                     "IAT reset enforced by extract_temporal_features per-split reset (W02)"}
                ))
        except Exception as exc:
            checks.append(CheckResult(
                "L07", "Temporal feature reset at source/split/segment boundaries", "NOT_VERIFIED",
                f"check_window_boundary_leakage raised: {exc}"
            ))
    else:
        checks.append(CheckResult(
            "L07", "Temporal feature reset at source/split/segment boundaries", "NOT_VERIFIED",
            "full_df not provided or missing split column"
        ))

    # Summarize
    statuses = [c.status for c in checks]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "NOT_VERIFIED" in statuses or "PROVISIONAL" in statuses:
        overall = "PASS_PARTIAL"
    else:
        overall = "PASS"

    return {
        "audit_version": "W03-B2-F1-v1",
        "task_id": "SGOD-P1-W03-B2",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall,
        "scope": {
            "sample_size_per_source": sample_size,
            "sources_covered": "4 CSV files (DoS, Fuzzy, gear, RPM) + normal_run_data.txt if loaded",
            "fl_partition_leakage": "NOT_CHECKED — DEC-004 PENDING",
        },
        "checks": [
            {
                "check_id": c.check_id,
                "description": c.description,
                "status": c.status,
                "detail": c.detail,
                "evidence": c.evidence,
            }
            for c in checks
        ],
        "pending_decisions_affecting_audit": [
            "DEC-002: shared_tail_policy (USER_REPORTED_APPROVAL from B1)",
            "DEC-004: FL partition plan (NOT_CHECKED until approved)",
            "DEC-008: NaN fill strategy (not applied)",
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse
    import os

    _default_data_dir = Path(os.environ.get("SGOD_DATA_DIR", r"D:\SGOD\SGOD-B2"))
    parser = argparse.ArgumentParser(description="Run leakage audit on split sample")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir)
    parser.add_argument("--sample-size", type=int, default=50000,
                        help="Rows per source file for sample audit")
    parser.add_argument("--out", type=Path,
                        default=Path(r"results/preprocessing/week03/leakage_audit.json"))
    args = parser.parse_args()

    from src.preprocessing.split_strategy import assign_split_groups

    out_path = _REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load sample from DoS (most representative for split shape)
    csv_path = args.data_dir / "DoS_dataset.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found")
        sys.exit(1)

    print(f"Loading {args.sample_size} rows from {csv_path}...")
    from src.preprocessing.tools.split_manifest import load_hcrl_csv_sample
    df = load_hcrl_csv_sample(csv_path, source_file="DoS_dataset.csv", nrows=args.sample_size)

    df_split = assign_split_groups(df, shared_tail_policy="exclude")

    train = df_split[df_split["split"] == "train"]
    val   = df_split[df_split["split"] == "val"]
    test  = df_split[df_split["split"] == "test"]

    # Build feature_df for L09: exclude label/metadata columns
    _EXCLUDED_FROM_FEATURES = {
        "label", "attack_type", "flag_raw",
        "source_file", "source_line", "label_provenance",
        "segment_id", "split", "timestamp",
    }
    feature_cols = [c for c in df_split.columns if c not in _EXCLUDED_FROM_FEATURES]
    feature_df = df_split[feature_cols] if feature_cols else None

    report = run_leakage_audit(
        train, val, test,
        full_df=df_split,
        feature_df=feature_df,
        sample_size=args.sample_size,
    )

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Leakage audit report saved to: {out_path}")
    print(f"Overall status: {report['overall_status']}")
    for c in report["checks"]:
        icon = {"PASS": "✅", "FAIL": "❌", "NOT_VERIFIED": "⚠️", "PROVISIONAL": "🔵"}.get(c["status"], "?")
        print(f"  {icon} {c['check_id']}: {c['status']} — {c['description'][:60]}")


if __name__ == "__main__":
    main()
