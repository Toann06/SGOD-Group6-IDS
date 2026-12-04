"""Exploratory Data Analysis (EDA) runner for SGOD IDS datasets.

Supports real Group B CSV datasets or clearly marked MOCK demonstration data.
Generates JSON summary + publication-ready PNG plots inside `outputs/eda/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless reproducibility
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.a2_input_spec.feature_config import FeatureSpec, get_default_feature_spec
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.schema import validate_dataframe_schema


def run_eda(
    df: pd.DataFrame,
    output_dir: Union[str, Path],
    spec: Optional[FeatureSpec] = None,
    is_mock: bool = True,
) -> Dict[str, Any]:
    """Run structural, quality, imbalance, and leakage EDA and save plots."""
    active_spec = spec or get_default_feature_spec()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    report = validate_dataframe_schema(
        df,
        spec=active_spec,
        require_label=True,
        strict_feature_order=False,
        allow_extra_columns=False,
        allow_missing_values=True,
        check_ranges=True,
    )

    feature_cols = list(active_spec.feature_order)
    label_col = active_spec.label_column
    tag = "[MOCK DATA DEMONSTRATION - NOT EXPERIMENTAL SGOD DATA]" if is_mock else "[SGOD DATASET]"

    label_counts = df[label_col].value_counts().to_dict()
    total = len(df)
    label_pct = {str(k): round(100.0 * v / total, 2) for k, v in label_counts.items()}
    majority_n = max(label_counts.values())
    minority_n = min(label_counts.values())

    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    dup_features = int(df.duplicated(subset=feature_cols).sum())
    dup_exact = int(df.duplicated(subset=feature_cols + [label_col]).sum())

    numeric_df = df[feature_cols].astype(float)
    desc = numeric_df.describe().round(3).to_dict()
    corr = numeric_df.corr().fillna(0.0)

    # Check proxy correlation with binary attack indicator (quick leakage screen)
    binary_target = (~df[label_col].isin(active_spec.default_benign_labels)).astype(float)
    target_corr = {
        col: round(float(numeric_df[col].corr(binary_target)), 4)
        if numeric_df[col].std() > 0
        else 0.0
        for col in feature_cols
    }

    summary: Dict[str, Any] = {
        "data_status": "MOCK_DEMONSTRATION" if is_mock else "REAL_DATA",
        "schema_version": active_spec.schema_version,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "feature_order": feature_cols,
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "missing_values_per_column": missing_per_col,
        "duplicate_feature_rows": dup_features,
        "duplicate_exact_rows": dup_exact,
        "label_distribution_counts": {str(k): int(v) for k, v in label_counts.items()},
        "label_distribution_pct": label_pct,
        "imbalance_ratio_max_min": round(float(majority_n / max(minority_n, 1)), 2),
        "target_binary_pearson_corr": target_corr,
        "leakage_columns_detected": list(report.dropped_leakage_columns),
        "warnings": report.warnings,
        "numerical_summary": desc,
    }

    # Plot 1: Class Distribution
    fig, ax = plt.subplots(figsize=(9, 4.8))
    order = list(label_counts.keys())
    counts = [label_counts[k] for k in order]
    bars = ax.bar(order, counts, color=sns.color_palette("Set2", len(order)))
    ax.set_title(f"Label Distribution\n{tag}", fontsize=11, fontweight="bold")
    ax.set_ylabel("Sample Count")
    ax.set_xlabel("Class Label")
    plt.xticks(rotation=25, ha="right")
    for bar, c in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.015,
            f"{c} ({100*c/total:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(out_path / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Numerical Feature Distributions (Histogram grid)
    n_cols = 5
    n_rows = int(np.ceil(len(feature_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.2 * n_rows))
    axes_flat = np.ravel(axes)
    for idx, col in enumerate(feature_cols):
        ax_i = axes_flat[idx]
        ax_i.hist(numeric_df[col].dropna(), bins=25, color="#4C72B0", edgecolor="white", alpha=0.85)
        ax_i.set_title(col, fontsize=10)
        ax_i.tick_params(labelsize=8)
    for idx in range(len(feature_cols), len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.suptitle(f"Feature Value Distributions — {tag}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path / "02_feature_distributions.png", dpi=150)
    plt.close(fig)

    # Plot 3: Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, square=True, ax=ax, annot_kws={"size": 8})
    ax.set_title(f"Pearson Feature Correlation Matrix\n{tag}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Plot 4: can_id & data_3 vs Class (if present)
    if "can_id" in df.columns and "data_3" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        sns.boxplot(data=df, x=label_col, y="can_id", ax=axes[0])
        axes[0].set_title("can_id by Class", fontsize=10)
        axes[0].tick_params(axis="x", rotation=25)
        sns.boxplot(data=df, x=label_col, y="data_3", ax=axes[1])
        axes[1].set_title("data_3 by Class", fontsize=10)
        axes[1].tick_params(axis="x", rotation=25)
        fig.suptitle(f"Class-Conditional Feature Patterns — {tag}", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_path / "04_class_feature_boxplots.png", dpi=150)
        plt.close(fig)

    (out_path / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    mock_df = generate_mock_can_dataset(
        n_samples=3000, seed=42, include_leakage_columns=True, inject_missing_count=15
    )
    res = run_eda(
        mock_df,
        output_dir=Path(__file__).resolve().parents[2] / "outputs" / "eda",
        is_mock=True,
    )
    print(f"EDA completed ({res['data_status']}), shape={res['shape']}")
