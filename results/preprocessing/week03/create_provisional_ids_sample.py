#!/usr/bin/env python3
"""
create_provisional_ids_sample.py — SGOD-P1-W03-B2 REM-005
==========================================================
Tạo provisional IDS sample artifact cho contract verification.
KHÔNG phải full IDS-ready dataset — chỉ dùng để verify dtype/shape/feature-order contract.

Usage:
    $env:SGOD_DATA_DIR="D:\SGOD\SGOD-B2"
    python results/preprocessing/week03/create_provisional_ids_sample.py
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO))

from src.preprocessing.split_strategy import assign_split_groups
from src.preprocessing.feature_extraction import (
    extract_temporal_features, extract_frame_features,
    TEMPORAL_FEATURES, FRAME_FEATURES_WITH_ID, FRAME_FEATURES_WITHOUT_ID,
)
from src.preprocessing.tools.dataset_manifest import BASELINE_A_FEATURES, BASELINE_B_FEATURES

DATA_DIR = Path(os.environ.get("SGOD_DATA_DIR", r"D:\SGOD\SGOD-B2"))
OUT_DIR = _REPO / "results/preprocessing/week03/provisional_ids_sample"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_SIZE = 5000

HCRL_COLS = ["timestamp","can_id","dlc",
             "data_0","data_1","data_2","data_3",
             "data_4","data_5","data_6","data_7","flag_raw"]

def main():
    csv_path = DATA_DIR / "DoS_dataset.csv"
    print(f"Loading {SAMPLE_SIZE} rows from {csv_path}...")
    from src.preprocessing.tools.split_manifest import load_hcrl_csv_sample
    df = load_hcrl_csv_sample(csv_path, source_file="DoS_dataset.csv", nrows=SAMPLE_SIZE)

    df_split = assign_split_groups(df, shared_tail_policy="exclude")
    train_raw = df_split[df_split["split"] == "train"].copy().reset_index(drop=True)
    print(f"  Train rows: {len(train_raw)}")

    # Feature extraction (W02 API)
    temp = extract_temporal_features(train_raw)
    frame = extract_frame_features(train_raw)

    # Merge: use frame output (has can_id_int, dlc, data_*, payload_mask_*)
    # and temporal output (has inter_arrival_time, global_iat, etc.)
    temp_new = [c for c in temp.columns if c not in train_raw.columns]
    frame_new = [c for c in frame.columns if c not in train_raw.columns]
    # frame already includes dlc and data_*, but we need can_id_int from frame
    # Rebuild train_full from frame output + temporal features + label/split cols
    keep_meta = ["timestamp", "source_file", "source_line", "label", "attack_type", "split", "flag_raw"]
    meta_df = train_raw[[c for c in keep_meta if c in train_raw.columns]].reset_index(drop=True)
    train_full = pd.concat([
        frame.reset_index(drop=True),
        temp[temp_new].reset_index(drop=True),
        meta_df,
    ], axis=1)
    # Remove duplicate columns
    train_full = train_full.loc[:, ~train_full.columns.duplicated()]

    # Build X/y arrays
    feat_a_avail = [f for f in BASELINE_A_FEATURES if f in train_full.columns]
    feat_b_avail = [f for f in BASELINE_B_FEATURES if f in train_full.columns]

    X_a = train_full[feat_a_avail].values.astype(np.float32)
    X_b = train_full[feat_b_avail].values.astype(np.float32)
    y   = train_full["label"].values.astype(np.int64)

    # Save
    np.save(str(OUT_DIR / "X_train_provisional_baseline_a.npy"), X_a)
    np.save(str(OUT_DIR / "X_train_provisional_baseline_b.npy"), X_b)
    np.save(str(OUT_DIR / "y_train_provisional.npy"), y)

    nan_a = int(np.isnan(X_a).sum())
    nan_b = int(np.isnan(X_b).sum())

    # NOT_READY marker
    with open(OUT_DIR / "NOT_READY_FOR_TRAINING.txt", "w", encoding="utf-8") as f:
        f.write("PROVISIONAL — NOT READY FOR TRAINING\n")
        f.write("=" * 50 + "\n\n")
        f.write("Active blockers preventing IDS training release:\n")
        f.write("  BLK-001: label_provenance string mismatch (B2: observed/inferred vs B1/B3/C1: observed_flag/inferred_from_source) — PENDING mentor\n")
        f.write("  DEC-002: shared_tail_policy USER_REPORTED_APPROVAL only — pending formal mentor confirmation\n")
        f.write("  DEC-008: NaN fill strategy PENDING — temporal features retain NaN at split/segment boundaries\n")
        f.write("  DEC-W03-04: normalization scope PENDING — only IAT is normalized; other features pending decision\n\n")
        f.write("Artifact summary:\n")
        f.write(f"  Source: DoS_dataset.csv (first {SAMPLE_SIZE} rows)\n")
        f.write(f"  Split: train only (sample)\n")
        f.write(f"  X_a (Baseline-A): {X_a.shape}, dtype={X_a.dtype}, NaN count={nan_a}\n")
        f.write(f"  X_b (Baseline-B): {X_b.shape}, dtype={X_b.dtype}, NaN count={nan_b}\n")
        f.write(f"  y: {y.shape}, dtype={y.dtype}\n")
        f.write(f"  Features A: {feat_a_avail}\n")
        f.write(f"  Features B: {feat_b_avail}\n")

    # Metadata JSON
    meta = {
        "task_id": "SGOD-P1-W03-B2",
        "purpose": "contract_verification_only",
        "ready_for_training": False,
        "blockers": ["BLK-001", "DEC-002", "DEC-008", "DEC-W03-04"],
        "source": "DoS_dataset.csv",
        "sample_size": SAMPLE_SIZE,
        "train_rows": len(train_raw),
        "baseline_a": {
            "shape": list(X_a.shape),
            "dtype": str(X_a.dtype),
            "features": feat_a_avail,
            "nan_count": nan_a,
        },
        "baseline_b": {
            "shape": list(X_b.shape),
            "dtype": str(X_b.dtype),
            "features": feat_b_avail,
            "nan_count": nan_b,
        },
        "y": {"shape": list(y.shape), "dtype": str(y.dtype)},
        "note": "NaN values in temporal features (IAT) at split boundaries are expected (DEC-008 PENDING).",
    }
    (OUT_DIR / "provisional_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"  X_a: {X_a.shape} {X_a.dtype}  NaN={nan_a}")
    print(f"  X_b: {X_b.shape} {X_b.dtype}  NaN={nan_b}")
    print(f"  y:   {y.shape} {y.dtype}")
    print(f"Saved to: {OUT_DIR}")
    print("NOTE: NOT_READY_FOR_TRAINING — see blocker list above.")

if __name__ == "__main__":
    main()
