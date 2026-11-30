#!/usr/bin/env python3
"""
run_normalization_audit.py -- REM-001: Real-data normalization verification
===========================================================================
SESSION-006 fix: trước đây script này load raw CSV mà không chạy feature
extraction, dẫn đến inter_arrival_time không tồn tại và N01-N04 NOT_VERIFIED.

Fix: dùng extract_temporal_features() (W02 API) trên data đã split, để IAT
được tính đúng (reset tại source/split boundaries), rồi mới chạy audit.

PROVISIONAL: DEC-008 (NaN fill) và DEC-W03-04 (normalize scope) vẫn PENDING.
Không tự ý fill NaN, không mở rộng normalize sang 23 features.

Usage:
    python results/preprocessing/week03/run_normalization_audit.py
    SGOD_DATA_DIR=D:/SGOD/SGOD-B2 python results/preprocessing/week03/run_normalization_audit.py
"""
import json
import logging
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Config — dùng SGOD_DATA_DIR, không hardcode absolute path
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("SGOD_DATA_DIR", r"D:\SGOD\SGOD-B2"))
OUT_DIR = _REPO_ROOT / "results" / "preprocessing" / "week03"
SAMPLE_SIZE = 20000  # rows per source (nhỏ hơn để feature extraction nhanh)
SOURCE_FILE = "DoS_dataset.csv"

# HCRL CSV column names (no header)
_HCRL_CSV_COLS = [
    "timestamp", "can_id", "dlc",
    "data_0", "data_1", "data_2", "data_3",
    "data_4", "data_5", "data_6", "data_7", "flag_raw"
]

def load_hcrl_csv(path: Path, nrows: int) -> pd.DataFrame:
    """Load HCRL CSV (no header) with standard schema columns."""
    df = pd.read_csv(
        path, header=None, names=_HCRL_CSV_COLS, nrows=nrows,
        dtype={"can_id": str, "flag_raw": str}
    )
    df["source_file"] = path.name
    df["source_line"] = range(1, len(df) + 1)
    # Derive label from flag_raw using W02 contract
    flag = df["flag_raw"].str.strip().str.upper()
    df["label"] = flag.map({"R": 0, "T": 1}).fillna(-1).astype(int)
    df["attack_type"] = flag.map({"R": "normal", "T": "attack"}).fillna("unknown")
    return df


def main():
    from src.preprocessing.split_strategy import assign_split_groups
    from src.preprocessing.feature_extraction import extract_temporal_features
    from src.preprocessing.tools.normalization_audit import run_normalization_audit

    csv_path = DATA_DIR / SOURCE_FILE
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Set SGOD_DATA_DIR env var.")
        sys.exit(1)

    print(f"[REM-001] Loading {SAMPLE_SIZE} rows from {csv_path.name}...")
    from src.preprocessing.tools.split_manifest import load_hcrl_csv_sample
    df = load_hcrl_csv_sample(csv_path, source_file=SOURCE_FILE, nrows=SAMPLE_SIZE)
    print(f"  Loaded {len(df)} rows, columns: {list(df.columns)}")

    # Step 1: Split BEFORE temporal feature extraction (per W02 contract)
    print("[REM-001] Assigning split groups (shared_tail_policy=exclude)...")
    df_split = assign_split_groups(df, shared_tail_policy="exclude")
    split_counts = df_split["split"].value_counts().to_dict()
    print(f"  Split counts: {split_counts}")

    train_raw = df_split[df_split["split"] == "train"].copy()
    val_raw   = df_split[df_split["split"] == "val"].copy()
    test_raw  = df_split[df_split["split"] == "test"].copy()

    if len(train_raw) == 0 or len(val_raw) == 0:
        print("ERROR: Empty train or val split — cannot run normalization audit.")
        sys.exit(1)

    # Step 2: Extract temporal features PER SPLIT (reset at split boundaries)
    # This ensures IAT resets at split boundaries — no future lookahead
    print("[REM-001] Extracting temporal features (per-split, causal-only)...")
    train_temp = extract_temporal_features(train_raw)
    val_temp   = extract_temporal_features(val_raw)
    test_temp  = extract_temporal_features(test_raw)

    # Combine raw + temporal features (keep label/metadata columns for audit checks)
    def merge_temporal(raw: pd.DataFrame, temp: pd.DataFrame) -> pd.DataFrame:
        """Merge raw columns with computed temporal features."""
        return pd.concat([
            raw.reset_index(drop=True),
            temp.reset_index(drop=True)
        ], axis=1)

    train_df = merge_temporal(train_raw, train_temp)
    val_df   = merge_temporal(val_raw,   val_temp)
    test_df  = merge_temporal(test_raw,  test_temp)

    # Verify IAT is now present
    iat_col = "inter_arrival_time"
    if iat_col not in train_df.columns:
        print(f"ERROR: '{iat_col}' not found after feature extraction!")
        sys.exit(1)

    train_iat = train_df[iat_col].dropna()
    val_iat   = val_df[iat_col].dropna()
    test_iat  = test_df[iat_col].dropna()
    print(f"  IAT non-NaN: train={len(train_iat)}, val={len(val_iat)}, test={len(test_iat)}")
    print(f"  IAT train stats: mean={train_iat.mean():.6f}, std={train_iat.std():.6f}, "
          f"min={train_iat.min():.6f}, max={train_iat.max():.6f}")
    print(f"  IAT NaN count: train={train_df[iat_col].isna().sum()}, "
          f"val={val_df[iat_col].isna().sum()}, test={test_df[iat_col].isna().sum()}")

    # Step 3: Run normalization audit
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[REM-001] Running normalization audit...")
    report = run_normalization_audit(
        train_df, val_df, test_df,
        out_dir=OUT_DIR,
        sample_size=SAMPLE_SIZE
    )

    # Annotate with run metadata
    report["run_metadata"] = {
        "source_file": SOURCE_FILE,
        "sample_size": SAMPLE_SIZE,
        "split_counts": split_counts,
        "iat_train_mean": float(train_iat.mean()) if len(train_iat) > 0 else None,
        "iat_train_std": float(train_iat.std()) if len(train_iat) > 0 else None,
        "iat_train_nan_count": int(train_df[iat_col].isna().sum()),
        "iat_val_nan_count": int(val_df[iat_col].isna().sum()),
        "feature_extraction_method": "extract_temporal_features (W02 API, per-split reset)",
        "split_boundary_reset": True,
        "data_dir_env": "SGOD_DATA_DIR",
        "rem_session": "SESSION-006-REM-001"
    }

    out_path = OUT_DIR / "normalization_audit.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[REM-001] Normalization audit saved to: {out_path}")
    print(f"Overall status: {report['overall_status']}")
    for c in report["checks"]:
        icon = {"PASS": "✅", "FAIL": "❌", "NOT_VERIFIED": "⚠️",
                "PROVISIONAL": "🔵"}.get(c["status"], "?")
        print(f"  {icon} {c['check_id']}: {c['status']} — {c['description']}")
        if c.get("evidence"):
            for k, v in list(c["evidence"].items())[:3]:
                print(f"      {k}: {v}")


if __name__ == "__main__":
    main()
