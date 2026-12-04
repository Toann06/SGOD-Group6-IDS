"""End-to-end demonstration of SGOD A2 Preprocessing Pipeline (MOCK DATA).

Demonstrates:
1. Generating MOCK CAN-Bus-like data (with leakage columns + missing values).
2. Running split-first preprocessing (avoiding data leakage) in Multiclass & Binary modes.
3. Saving & loading versioned preprocessing artifacts.
4. Single-sample (dict with shuffled keys) and batch inference consistency.
5. Plugging in a custom schema (showing readiness for real Group B data).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from src.a2_input_spec.feature_config import FEATURE_ORDER, SCHEMA_VERSION
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.preprocessing import IDSPreprocessingPipeline


def main() -> None:
    print(f"=== SGOD A2 Pipeline Demo (Schema: {SCHEMA_VERSION}) ===")
    print(f"Canonical FEATURE_ORDER ({len(FEATURE_ORDER)}): {FEATURE_ORDER}")

    # 1. Generate MOCK dataset (with metadata/leakage columns and missing values)
    df_mock = generate_mock_can_dataset(
        n_samples=600,
        seed=42,
        include_leakage_columns=True,
        inject_missing_count=6,
    )
    print(f"[MOCK] Raw dataset shape: {df_mock.shape}")

    # 2. Multiclass preprocessing (split BEFORE fit!)
    mc_pipe = IDSPreprocessingPipeline(task_mode="multiclass", scaler_type="standard")
    mc_splits = mc_pipe.fit_transform_split(df_mock, val_size=0.15, test_size=0.15)
    print(
        "[Multiclass] Train/Val/Test shapes:",
        mc_splits.X_train.shape,
        mc_splits.X_val.shape,
        mc_splits.X_test.shape,
        "| dtype:",
        mc_splits.X_train.dtype,
        mc_splits.y_train.dtype,
    )
    print(f"[Multiclass] Dropped missing rows: {mc_splits.rows_dropped_missing}")
    print(f"[Multiclass] Excluded leakage columns: {mc_splits.validation_report.dropped_leakage_columns}")

    # 3. Save & Reload artifact
    art_path = ROOT_DIR / "artifacts" / "mock_multiclass_pipeline.joblib"
    saved_joblib, saved_meta = mc_pipe.save(art_path)
    loaded_pipe = IDSPreprocessingPipeline.load(saved_joblib)
    print(f"[Artifact] Saved & reloaded: {saved_joblib.name}, {saved_meta.name}")

    # 4. Single-sample inference with shuffled dict key order (must match batch order!)
    shuffled_sample = {
        "data_7": 12,
        "data_0": 100,
        "dlc": 8,
        "can_id": 0x120,
        "data_6": 34,
        "data_5": 56,
        "data_4": 78,
        "data_3": 90,
        "data_2": 210,
        "data_1": 45,
    }
    x_single_1d = loaded_pipe.transform_single(shuffled_sample, squeeze_1d=True)
    x_single_2d = loaded_pipe.transform_single(shuffled_sample, squeeze_1d=False)
    print(f"[Inference Single] 1D shape={x_single_1d.shape}, 2D shape={x_single_2d.shape}, dtype={x_single_1d.dtype}")

    # 5. Shuffled-column DataFrame batch inference consistency check
    batch_df = df_mock[list(reversed(FEATURE_ORDER))].dropna().head(5)
    x_batch = loaded_pipe.transform_batch(batch_df, strict_order=False)
    x_batch_canonical = loaded_pipe.transform_batch(batch_df[list(FEATURE_ORDER)], strict_order=True)
    assert np.allclose(x_batch, x_batch_canonical), "CSV order independence failed!"
    print(f"[Inference Batch] shape={x_batch.shape}, order-invariant check PASSED.")

    # 6. Binary mode demo
    bin_pipe = IDSPreprocessingPipeline(task_mode="binary", scaler_type="minmax")
    bin_splits = bin_pipe.fit_transform_split(df_mock, val_size=0.15, test_size=0.15)
    bin_art_path = ROOT_DIR / "artifacts" / "mock_binary_pipeline.joblib"
    bin_pipe.save(bin_art_path)
    print(
        f"[Binary] Train shape={bin_splits.X_train.shape}, unique y={np.unique(bin_splits.y_train).tolist()}, "
        f"min={bin_splits.X_train.min():.4f}, max={bin_splits.X_train.max():.4f}"
    )


if __name__ == "__main__":
    main()
