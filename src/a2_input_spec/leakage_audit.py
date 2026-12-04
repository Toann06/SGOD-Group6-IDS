"""Comprehensive Data Leakage Audit for SGOD A2 Schema 1.0.0 & Integrated Pipeline.

Audits all leakage vectors across features, metadata, observation identity,
temporal ordering, shared-tail handling, causal window boundary resets, and scalers.
Distinguishes normal CAN periodic payload hash collisions from real physical leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.a2_input_spec.feature_config import (
    EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS,
    FORBIDDEN_TARGET_NAMES,
    HCRL_SHARED_TAIL_SOURCES,
    HCRL_SHARED_TAIL_TS_END,
    HCRL_SHARED_TAIL_TS_START,
)


@dataclass
class LeakageAuditReport:
    """Structured results from auditing all required A2 leakage checks."""

    overall_status: str  # "PASS", "PASS_WITH_WARNINGS", "FAIL"
    forbidden_columns_in_features: List[str] = field(default_factory=list)
    suspicious_derived_columns: List[str] = field(default_factory=list)
    observation_identity_overlap_pairs: Dict[str, int] = field(default_factory=dict)
    can_content_duplicate_info: Dict[str, Any] = field(default_factory=dict)
    shared_tail_violations: int = 0
    temporal_inversion_sources: List[str] = field(default_factory=list)
    window_boundary_reset_ok: Optional[bool] = None
    scaler_train_only_ok: Optional[bool] = None
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def has_leakage(self) -> bool:
        return self.overall_status == "FAIL"


def _observation_key_set(df: pd.DataFrame) -> set:
    if df.empty:
        return set()
    if "source_file" in df.columns and "source_line" in df.columns:
        return set(zip(df["source_file"].astype(str), df["source_line"].astype(str)))
    return set()


def _timestamp_payload_key_set(df: pd.DataFrame) -> set:
    needed = ["timestamp", "can_id", "dlc"] + [f"data_{i}" for i in range(8)]
    present = [c for c in needed if c in df.columns]
    if "timestamp" not in present or len(present) < 3 or df.empty:
        return set()
    sub = df[present].copy()
    sub["timestamp"] = pd.to_numeric(sub["timestamp"], errors="coerce").round(6).fillna(-1.0)
    sub["can_id"] = sub["can_id"].astype(str).str.strip().str.lower()
    for col in present:
        if col not in ("timestamp", "can_id"):
            sub[col] = sub[col].fillna("__NULL__").astype(str).str.strip().str.lower()
    return set(map(tuple, sub.to_numpy()))


def _detect_shared_tail_mask(df: pd.DataFrame) -> pd.Series:
    if "source_file" not in df.columns or "timestamp" not in df.columns or df.empty:
        return pd.Series(False, index=df.index)
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    return (
        df["source_file"].isin(HCRL_SHARED_TAIL_SOURCES)
        & (ts >= HCRL_SHARED_TAIL_TS_START)
        & (ts <= HCRL_SHARED_TAIL_TS_END)
    )


def audit_pipeline_leakage(
    feature_columns: Sequence[str],
    train_meta: Optional[pd.DataFrame] = None,
    val_meta: Optional[pd.DataFrame] = None,
    test_meta: Optional[pd.DataFrame] = None,
    X_train: Optional[np.ndarray] = None,
    scaler: Optional[Any] = None,
    temporal_features_df: Optional[pd.DataFrame] = None,
    full_split_meta: Optional[pd.DataFrame] = None,
    gap_seconds: float = 1.0,
) -> LeakageAuditReport:
    """Run all Section 10 Data Leakage checks and return a structured report."""
    report = LeakageAuditReport(overall_status="PASS")
    feat_set = set(feature_columns)

    # 1. Target & Metadata exclusion check
    forbidden_exact = sorted(
        feat_set.intersection(set(EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS).union(FORBIDDEN_TARGET_NAMES))
    )
    report.forbidden_columns_in_features = forbidden_exact

    # Suspicious substring check (excluding legitimate CAN feature names like payload_mask / can_id_int)
    suspicious = sorted(
        col
        for col in feature_columns
        if col not in forbidden_exact
        and any(tok in col.lower() for tok in ("label", "flag_raw", "attack_type", "provenance", "source_file", "source_line"))
    )
    report.suspicious_derived_columns = suspicious

    # 2. CAN ID shortcut warning (B1/B2 empirical finding on HCRL DoS ID 0000)
    if "can_id" in feat_set or "can_id_int" in feat_set:
        report.warnings.append(
            "CAN ID shortcut risk: B1/B2 verified DoS attack frames in HCRL use CAN ID '0000' "
            "exclusively (100% class proxy in DoS_dataset.csv). Also evaluate Baseline-B without CAN ID."
        )

    # 3. Observation identity overlap across train / val / test
    splits = {"train": train_meta, "val": val_meta, "test": test_meta}
    active_splits = {k: v for k, v in splits.items() if v is not None and not v.empty}
    pair_list = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pair_list:
        if a in active_splits and b in active_splits:
            obs_a = _observation_key_set(active_splits[a])
            obs_b = _observation_key_set(active_splits[b])
            ts_a = _timestamp_payload_key_set(active_splits[a])
            ts_b = _timestamp_payload_key_set(active_splits[b])
            n_overlap = len(obs_a & obs_b) + len(ts_a & ts_b)
            report.observation_identity_overlap_pairs[f"{a}__{b}"] = n_overlap

    # 4. Shared-tail leakage check across active evaluation splits
    tail_rows = 0
    for sname, sdf in active_splits.items():
        tmask = _detect_shared_tail_mask(sdf)
        cnt = int(tmask.sum())
        if cnt > 0:
            tail_rows += cnt
    report.shared_tail_violations = tail_rows
    if tail_rows > 0:
        report.warnings.append(
            f"Detected {tail_rows} HCRL shared-tail rows inside active train/val/test evaluation splits."
        )

    # 5. Temporal chronological check per source_file
    if "train" in active_splits and "test" in active_splits:
        tr, te = active_splits["train"], active_splits["test"]
        if "timestamp" in tr.columns and "timestamp" in te.columns:
            tr_ts_all = pd.to_numeric(tr["timestamp"], errors="coerce")
            te_ts_all = pd.to_numeric(te["timestamp"], errors="coerce")
            if "source_file" in tr.columns and "source_file" in te.columns:
                common = set(tr["source_file"].dropna()) & set(te["source_file"].dropna())
                for src in sorted(common):
                    tr_s = tr_ts_all[tr["source_file"] == src].dropna()
                    te_s = te_ts_all[te["source_file"] == src].dropna()
                    if not tr_s.empty and not te_s.empty and float(tr_s.max()) > float(te_s.min()):
                        report.temporal_inversion_sources.append(str(src))
            elif not tr_ts_all.dropna().empty and not te_ts_all.dropna().empty:
                if float(tr_ts_all.max()) > float(te_ts_all.min()):
                    report.temporal_inversion_sources.append("<global>")

    # 6. Temporal window boundary reset verification
    if temporal_features_df is not None and not temporal_features_df.empty and full_split_meta is not None:
        if "global_iat" in temporal_features_df.columns and len(temporal_features_df) == len(full_split_meta):
            reset_ok = True
            prev_src = None
            prev_spl = None
            prev_seg = None
            prev_ts = None
            has_src = "source_file" in full_split_meta.columns
            has_spl = "split" in full_split_meta.columns
            has_seg = "segment_id" in full_split_meta.columns
            has_ts = "timestamp" in full_split_meta.columns
            ts_nums = (
                pd.to_numeric(full_split_meta["timestamp"], errors="coerce").to_numpy()
                if has_ts
                else None
            )
            giat = temporal_features_df["global_iat"].to_numpy()
            for i in range(len(full_split_meta)):
                cur_src = full_split_meta["source_file"].iloc[i] if has_src else None
                cur_spl = full_split_meta["split"].iloc[i] if has_spl else None
                cur_seg = full_split_meta["segment_id"].iloc[i] if has_seg else None
                cur_ts = float(ts_nums[i]) if ts_nums is not None else None
                changed = (
                    i == 0
                    or (has_src and cur_src != prev_src)
                    or (has_spl and cur_spl != prev_spl)
                    or (has_seg and cur_seg != prev_seg)
                    or (
                        cur_ts is not None
                        and prev_ts is not None
                        and (cur_ts < prev_ts or (cur_ts - prev_ts) > gap_seconds)
                    )
                )
                if changed and not np.isnan(giat[i]):
                    reset_ok = False
                    break
                prev_src, prev_spl, prev_seg, prev_ts = cur_src, cur_spl, cur_seg, cur_ts
            report.window_boundary_reset_ok = reset_ok

    # 7. Scaler fit strictly on X_train verification
    if scaler is not None and X_train is not None:
        seen = getattr(scaler, "n_samples_seen_", None)
        if seen is not None:
            seen_arr = np.asarray(seen)
            report.scaler_train_only_ok = bool(np.all(seen_arr == X_train.shape[0]))

    # Final status aggregation
    has_hard_fail = (
        len(report.forbidden_columns_in_features) > 0
        or len(report.suspicious_derived_columns) > 0
        or any(v > 0 for v in report.observation_identity_overlap_pairs.values())
        or len(report.temporal_inversion_sources) > 0
        or (report.window_boundary_reset_ok is False)
        or (report.scaler_train_only_ok is False)
        or report.shared_tail_violations > 0
    )
    if has_hard_fail:
        report.overall_status = "FAIL"
    elif report.warnings:
        report.overall_status = "PASS_WITH_WARNINGS"
    else:
        report.overall_status = "PASS"

    return report
