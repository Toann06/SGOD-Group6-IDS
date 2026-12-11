"""SGOD-P2-W5-A3 Confusion Matrix Construction, Export & Visualization."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import MetricsValidationError, _resolve_class_order, validate_integer_labels


@dataclass(frozen=True)
class ConfusionMatrixResult:
    """Validated confusion matrix with rows=Actual, columns=Predicted."""

    class_order: tuple[str, ...]
    counts: np.ndarray
    normalized_by_true: np.ndarray
    total_samples: int
    axes: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_order": list(self.class_order),
            "axes": dict(self.axes),
            "total_samples": self.total_samples,
            "counts": self.counts.tolist(),
            "normalized_by_true": np.round(self.normalized_by_true, 6).tolist(),
        }


def build_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    task_mode: str = "multiclass",
    class_order: Sequence[str] | None = None,
) -> ConfusionMatrixResult:
    """Build exact confusion matrix with rows=Actual and cols=Predicted preserving class order."""
    classes = _resolve_class_order(task_mode, class_order)
    num_classes = len(classes)

    yt = validate_integer_labels(y_true, name="y_true", num_classes=num_classes)
    yp = validate_integer_labels(y_pred, name="y_pred", num_classes=num_classes)
    if yt.shape[0] != yp.shape[0]:
        raise MetricsValidationError(
            f"Sample count mismatch: len(y_true)={yt.shape[0]} != len(y_pred)={yp.shape[0]}."
        )

    counts = np.bincount(yt * num_classes + yp, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    row_sums = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts.astype(np.float64),
        row_sums,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_sums > 0,
    )
    return ConfusionMatrixResult(
        class_order=classes,
        counts=counts.astype(np.int64, copy=False),
        normalized_by_true=normalized,
        total_samples=int(yt.shape[0]),
        axes={"rows": "Actual", "columns": "Predicted"},
    )


def render_confusion_matrix_figure(
    cm: ConfusionMatrixResult,
    output_path: Path,
    *,
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> Path | None:
    """Render annotated confusion matrix heatmap PNG using headless matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = cm.normalized_by_true if normalize else cm.counts
    n = len(cm.class_order)

    fig, ax = plt.subplots(figsize=(max(5.5, 1.1 * n + 1.5), max(4.5, 0.95 * n + 1.5)))
    im = ax.imshow(data, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n)
    ax.set_xticks(ticks, labels=list(cm.class_order), rotation=30, ha="right")
    ax.set_yticks(ticks, labels=list(cm.class_order))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    thresh = float(data.max()) / 2.0 if data.size and float(data.max()) > 0 else 0.5
    for i in range(n):
        for j in range(n):
            count_val = int(cm.counts[i, j])
            if normalize:
                text = f"{cm.normalized_by_true[i, j]:.2%}\n({count_val})"
            else:
                text = f"{count_val:,}"
            val = float(data[i, j])
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_confusion_matrix_bundle(
    cm: ConfusionMatrixResult,
    *,
    cm_dir: Path,
    figures_dir: Path | None,
    prefix: str,
    title: str,
) -> dict[str, str | None]:
    """Persist confusion matrix CSV (Actual x Predicted), JSON, and optional PNG figures."""
    cm_dir.mkdir(parents=True, exist_ok=True)

    json_path = cm_dir / f"{prefix}_confusion_matrix.json"
    json_path.write_text(json.dumps(cm.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")

    csv_path = cm_dir / f"{prefix}_confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Actual\\Predicted", *cm.class_order])
        for row_name, row_vals in zip(cm.class_order, cm.counts.tolist()):
            writer.writerow([row_name, *row_vals])

    raw_png: Path | None = None
    norm_png: Path | None = None
    if figures_dir is not None:
        raw_png = render_confusion_matrix_figure(
            cm,
            figures_dir / f"{prefix}_cm_counts.png",
            title=f"{title} (Counts)",
            normalize=False,
        )
        norm_png = render_confusion_matrix_figure(
            cm,
            figures_dir / f"{prefix}_cm_normalized.png",
            title=f"{title} (Row-Normalized)",
            normalize=True,
        )

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "counts_png": str(raw_png) if raw_png else None,
        "normalized_png": str(norm_png) if norm_png else None,
    }
