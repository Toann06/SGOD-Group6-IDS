"""Tests for w05_a3.src.confusion_matrix."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix as sk_cm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from w05_a3.src.confusion_matrix import build_confusion_matrix, save_confusion_matrix_bundle


def test_confusion_matrix_axes_counts_and_class_order(tmp_path: Path) -> None:
    # Rows = Actual, Cols = Predicted; class 3 ("gear") absent in both true and pred must still stay.
    y_true = [0, 0, 1, 2, 4, 4]
    y_pred = [0, 1, 1, 0, 4, 2]
    classes = ["normal", "dos", "fuzzy", "gear", "rpm"]

    cm = build_confusion_matrix(y_true, y_pred, task_mode="multiclass", class_order=classes)
    expected = sk_cm(y_true, y_pred, labels=[0, 1, 2, 3, 4])

    assert cm.axes == {"rows": "Actual", "columns": "Predicted"}
    assert list(cm.class_order) == classes
    assert cm.counts.shape == (5, 5)
    assert np.array_equal(cm.counts, expected)
    # Row 2 (fuzzy actual=1, predicted normal=1): counts[2, 0] == 1
    assert cm.counts[2, 0] == 1
    # Row 0 (normal actual=2, predicted dos=1): counts[0, 1] == 1
    assert cm.counts[0, 1] == 1
    # Class 3 row & column must be zero-filled without dropping class.
    assert cm.counts[3, :].sum() == 0
    assert cm.counts[:, 3].sum() == 0

    bundle = save_confusion_matrix_bundle(
        cm,
        cm_dir=tmp_path / "cm",
        figures_dir=tmp_path / "fig",
        prefix="unit_test",
        title="Unit Test CM",
    )
    assert Path(bundle["json"]).is_file()
    csv_path = Path(bundle["csv"])
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["Actual\\Predicted", *classes]
    assert rows[1][0] == "normal"
    if bundle["counts_png"]:
        assert Path(bundle["counts_png"]).is_file()
    if bundle["normalized_png"]:
        assert Path(bundle["normalized_png"]).is_file()
