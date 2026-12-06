#!/usr/bin/env python3
"""
split_manifest.py — SGOD-P1-W03-B2  F2: Split Reproducibility
==============================================================
Tạo split manifest artifact cho purged temporal split.
Membership hash dựa trên observation identities (source_file, source_line) —
không chỉ row counts hay payload bytes.

Requires: split_strategy.py (kế thừa, không viết lại thuật toán)

PROVISIONAL: shared_tail_policy="exclude" theo DEC-002 USER_REPORTED_APPROVAL.
             NaN fill strategy = NOT APPLIED (DEC-008 PENDING).
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.split_strategy import (
    assign_split_groups,
    SEED, TRAIN_FRAC, VAL_FRAC, TEST_FRAC, GAP_FRAC,
    SHARED_TAIL_TS_START, SHARED_TAIL_TS_END, SHARED_TAIL_SOURCES,
)

# ---------------------------------------------------------------------------
# Observation identity
# ---------------------------------------------------------------------------

def compute_observation_identity(df: pd.DataFrame) -> pd.Series:
    """
    Stable identity = SHA-256(source_file|source_line).
    Uses (source_file, source_line) which are injected by can_parser.py.
    NaN in either column → 'NA'.
    """
    sf = df["source_file"].fillna("NA").astype(str)
    sl = df["source_line"].fillna(-1).astype(str)
    combined = sf + "|" + sl
    return combined.apply(lambda s: hashlib.sha256(s.encode()).hexdigest())


def compute_membership_hash(identities: pd.Series) -> str:
    """
    Stable hash of a split's membership: SHA-256 of sorted identity hashes joined by newlines.
    Sorted to be order-independent within the same split.
    """
    sorted_ids = sorted(identities.tolist())
    content = "\n".join(sorted_ids)
    return hashlib.sha256(content.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Per-source statistics
# ---------------------------------------------------------------------------

def compute_source_stats(df: pd.DataFrame) -> List[dict]:
    """Compute counts and timestamp ranges per source_file per split."""
    stats = []
    for src in sorted(df["source_file"].dropna().unique()):
        sub = df[df["source_file"] == src]
        for split in ["train", "val", "test", "purged", "excluded_shared_tail"]:
            s = sub[sub["split"] == split]
            if len(s) == 0:
                continue
            ts = pd.to_numeric(s["timestamp"], errors="coerce")
            stats.append({
                "source_file": src,
                "split": split,
                "rows": len(s),
                "attack": int((s["label"] == 1).sum()) if "label" in s.columns else None,
                "normal": int((s["label"] == 0).sum()) if "label" in s.columns else None,
                "unknown": int((~s["label"].isin([0, 1])).sum()) if "label" in s.columns else None,
                "ts_min": float(ts.min()) if not ts.empty else None,
                "ts_max": float(ts.max()) if not ts.empty else None,
            })
    return stats


# ---------------------------------------------------------------------------
# Manifest builder
# ---------------------------------------------------------------------------

def build_split_manifest(
    df: pd.DataFrame,
    dataset_identity_hash: str = "UNKNOWN",
    sample_size: Optional[int] = None,
    sample_method: Optional[str] = None,
) -> dict:
    """
    Build split manifest from an already-split DataFrame (must have 'split' column).

    Parameters
    ----------
    df : DataFrame after assign_split_groups() — must have columns:
         timestamp, source_file, source_line, label (optional), split
    dataset_identity_hash : from dataset_manifest.py
    sample_size : if sampling, the sample size per file
    sample_method : description of sampling method used
    """
    split_col = df["split"]
    identities = compute_observation_identity(df)

    membership_hashes: Dict[str, str] = {}
    split_counts: Dict[str, int] = {}
    for split_name in ["train", "val", "test", "purged", "excluded_shared_tail"]:
        mask = split_col == split_name
        ids_in_split = identities[mask]
        split_counts[split_name] = int(mask.sum())
        if mask.sum() > 0:
            membership_hashes[split_name] = compute_membership_hash(ids_in_split)
        else:
            membership_hashes[split_name] = "EMPTY"

    source_stats = compute_source_stats(df)

    manifest = {
        "manifest_version": "1.0",
        "task_id": "SGOD-P1-W03-B2",
        "generation_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_identity_hash": dataset_identity_hash,
        "schema_version": "v1",
        "feature_version": "v1",
        "split_algorithm": "purged_temporal_per_source",
        "split_algorithm_version": "W02-B2-v1",
        "split_parameters": {
            "seed": SEED,
            "train_frac": TRAIN_FRAC,
            "val_frac": VAL_FRAC,
            "test_frac": TEST_FRAC,
            "gap_frac": GAP_FRAC,
            "shared_tail_policy": "exclude",
            "shared_tail_ts_start": SHARED_TAIL_TS_START,
            "shared_tail_ts_end": SHARED_TAIL_TS_END,
            "shared_tail_sources": sorted(SHARED_TAIL_SOURCES),
        },
        "pending_decisions": {
            "DEC-002": "shared_tail_policy USER_REPORTED_APPROVAL from B1; pending mentor confirmation",
            "DEC-008": "NaN fill strategy PENDING — temporal features retain NaN at boundaries",
        },
        "split_counts": split_counts,
        "total_rows": len(df),
        "membership_hashes": membership_hashes,
        "membership_hash_method": (
            "SHA-256(sorted(SHA-256(source_file|source_line) for each row in split))"
        ),
        "source_stats": source_stats,
        "evidence_scope": {
            "sample_size_per_file": sample_size,
            "sample_method": sample_method,
            "reproducibility_claim": (
                "SAMPLE_ONLY — membership hashes verified on sample; "
                "full-dataset reproducibility not claimed"
            ) if sample_size else "FULL_DATA",
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# Two-run reproducibility verifier
# ---------------------------------------------------------------------------

def verify_two_run_reproducibility(
    df: pd.DataFrame,
    dataset_identity_hash: str = "UNKNOWN",
    sample_size: Optional[int] = None,
) -> dict:
    """
    Run assign_split_groups twice with identical parameters and compare membership hashes.
    Returns a result dict with 'reproducible': True/False and per-split comparison.
    """
    # Remove split column if present so we can re-split
    if "split" in df.columns:
        df_clean = df.drop(columns=["split"])
    else:
        df_clean = df.copy()

    # Run 1
    df_run1 = assign_split_groups(df_clean.copy(), shared_tail_policy="exclude")
    manifest_run1 = build_split_manifest(
        df_run1, dataset_identity_hash,
        sample_size=sample_size, sample_method="head_rows_per_source"
    )

    # Run 2 — identical inputs
    df_run2 = assign_split_groups(df_clean.copy(), shared_tail_policy="exclude")
    manifest_run2 = build_split_manifest(
        df_run2, dataset_identity_hash,
        sample_size=sample_size, sample_method="head_rows_per_source"
    )

    comparison: Dict[str, dict] = {}
    all_match = True
    for split_name in ["train", "val", "test", "purged", "excluded_shared_tail"]:
        h1 = manifest_run1["membership_hashes"].get(split_name)
        h2 = manifest_run2["membership_hashes"].get(split_name)
        match = (h1 == h2)
        if not match:
            all_match = False
        comparison[split_name] = {
            "run1_hash": h1,
            "run2_hash": h2,
            "match": match,
            "count_run1": manifest_run1["split_counts"].get(split_name, 0),
            "count_run2": manifest_run2["split_counts"].get(split_name, 0),
        }

    return {
        "reproducible": all_match,
        "comparison": comparison,
        "timestamp_run1": manifest_run1["generation_timestamp"],
        "timestamp_run2": manifest_run2["generation_timestamp"],
        "note": "generation_timestamp differs between runs (expected); membership_hashes must be identical",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_hcrl_csv_sample(csv_path: Path, source_file: str, nrows: Optional[int] = None) -> pd.DataFrame:
    """Load HCRL variable-DLC CSV rows via W02 parse_csv_row() so flag_raw/label are exact."""
    import csv
    from src.preprocessing.pipeline import parse_csv_row

    rows = []
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for line_no, raw_row in enumerate(reader, start=1):
            if nrows is not None and nrows > 0 and line_no > nrows:
                break
            if not raw_row:
                continue
            rows.append(parse_csv_row(raw_row, source_file=source_file, source_line=line_no))
    return pd.DataFrame(rows)


def main():
    import argparse
    import os

    _default_data_dir = Path(os.environ.get("SGOD_DATA_DIR", r"D:\SGOD\SGOD-B2"))
    parser = argparse.ArgumentParser(description="Build split manifest and verify reproducibility")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir)
    parser.add_argument("--sample-size", type=int, default=50000,
                        help="Rows per source file for sample-based verification (0=full)")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(r"results/preprocessing/week03"))
    parser.add_argument("--dataset-identity-hash", type=str, default="UNKNOWN")
    args = parser.parse_args()

    out_dir = Path(_REPO_ROOT) / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # For demo / quick check: load a sample from one file using W02 variable-DLC CSV parser
    sample_file = args.data_dir / "DoS_dataset.csv"
    if not sample_file.exists():
        print(f"ERROR: {sample_file} not found")
        sys.exit(1)

    print(f"Loading {args.sample_size} rows from {sample_file}...")
    df_sample = load_hcrl_csv_sample(sample_file, source_file="DoS_dataset.csv", nrows=args.sample_size)

    # Split the sample
    df_split = assign_split_groups(df_sample, shared_tail_policy="exclude")

    # Build manifest
    manifest = build_split_manifest(
        df_split,
        dataset_identity_hash=args.dataset_identity_hash,
        sample_size=args.sample_size,
        sample_method="head_rows_per_file",
    )

    # Reproducibility test
    print("Running two-run reproducibility test...")
    repro = verify_two_run_reproducibility(df_sample, args.dataset_identity_hash, args.sample_size)
    manifest["reproducibility_test"] = repro

    out_path = out_dir / "split_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Split manifest saved to: {out_path}")
    print(f"Reproducible: {repro['reproducible']}")
    for split, r in repro["comparison"].items():
        status = "✅ MATCH" if r["match"] else "❌ MISMATCH"
        print(f"  {split}: {status} (count={r['count_run1']})")


if __name__ == "__main__":
    main()
