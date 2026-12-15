"""Confusion Matrix computation, CSV/JSON export, and Matplotlib PNG rendering (Actual x Predicted)."""

from __future__ import annotations

import csv
import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.w05_a3.metrics import DEFAULT_CLASS_ORDER

try:
    _mpl = importlib.import_module("matplotlib")
    _mpl.use("Agg")
    plt: Any = importlib.import_module("matplotlib.pyplot")
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_order: Sequence[str] = DEFAULT_CLASS_ORDER,
) -> np.ndarray:
    """Compute canonical C x C integer confusion matrix (rows=Actual, cols=Predicted)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n_cls = len(class_order)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm


def _render_cm_png(
    matrix: np.ndarray,
    class_order: Sequence[str],
    title: str,
    out_path: Path,
    *,
    normalized: bool,
) -> bool:
    if not HAS_MATPLOTLIB or plt is None:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=160)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0 if normalized else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_order))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(list(class_order), rotation=25, ha="right", fontsize=9)
    ax.set_yticklabels(list(class_order), fontsize=9)
    ax.set_xlabel("Predicted label", fontsize=10, fontweight="bold")
    ax.set_ylabel("Actual label", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    thresh = float(matrix.max()) / 2.0 if matrix.size > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            txt = f"{val:.3f}" if normalized else f"{int(val):,}"
            color = "white" if val > thresh else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def export_confusion_matrix(
    cm: np.ndarray,
    *,
    run_id: str,
    class_order: Sequence[str],
    cm_dir: Path,
    fig_dir: Path,
    require_png: bool = True,
) -> dict[str, Any]:
    """Export confusion matrix as CSV, JSON, raw-count PNG, and row-normalized PNG."""
    if require_png and (not HAS_MATPLOTLIB or plt is None):
        raise RuntimeError(
            "MATPLOTLIB_REQUIRED: matplotlib is not installed; cannot generate required Confusion Matrix PNGs."
        )
    cm_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    slug = run_id.lower()

    csv_path = cm_dir / f"{slug}_confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["actual\\predicted", *class_order])
        for idx, cname in enumerate(class_order):
            w.writerow([cname, *[int(v) for v in cm[idx]]])

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1), dtype=np.float64)

    json_path = cm_dir / f"{slug}_confusion_matrix.json"
    payload = {
        "run_id": run_id,
        "axes": {"rows": "actual", "cols": "predicted"},
        "class_order": list(class_order),
        "counts": cm.tolist(),
        "row_normalized": [[round(float(v), 6) for v in row] for row in cm_norm],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    counts_png = fig_dir / f"{slug}_cm_counts.png"
    norm_png = fig_dir / f"{slug}_cm_normalized.png"
    c_ok = _render_cm_png(cm, class_order, f"{run_id} — Confusion Matrix (Counts)", counts_png, normalized=False)
    n_ok = _render_cm_png(cm_norm, class_order, f"{run_id} — Confusion Matrix (Row-Normalized)", norm_png, normalized=True)

    return {
        "csv": csv_path.name,
        "json": json_path.name,
        "counts_png": counts_png.name if c_ok else None,
        "normalized_png": norm_png.name if n_ok else None,
    }
