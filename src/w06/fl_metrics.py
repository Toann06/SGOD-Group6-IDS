"""W06: metrics đa lớp thuần numpy (không cần torch/sklearn) cho đánh giá global model và client."""
from __future__ import annotations
import numpy as np

CLASSES = ("normal", "dos", "fuzzy", "gear", "rpm")


def confusion_matrix(y_true, y_pred, num_classes: int = 5) -> np.ndarray:
    """cm[i, j] = số mẫu thật lớp i dự đoán lớp j."""
    y_true = np.asarray(y_true, np.int64); y_pred = np.asarray(y_pred, np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true và y_pred khác shape")
    if len(y_true) and (y_true.min() < 0 or y_true.max() >= num_classes or y_pred.min() < 0 or y_pred.max() >= num_classes):
        raise ValueError("nhãn ngoài [0, num_classes)")
    return np.bincount(y_true * num_classes + y_pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def summarize(cm: np.ndarray, classes=CLASSES) -> dict:
    """Precision/recall/F1 từng lớp, macro-F1 (lớp không có mẫu thật → bỏ khỏi macro, ghi support=0), accuracy."""
    cm = np.asarray(cm, np.int64); tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1).astype(float), cm.sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    present = support > 0
    out = {"accuracy": float(tp.sum() / cm.sum()) if cm.sum() else 0.0,
           "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
           "macro_recall": float(rec[present].mean()) if present.any() else 0.0,
           "attack_recall": float(tp[1:].sum() / support[1:].sum()) if support[1:].sum() else 0.0,
           "false_positive_rate": float(cm[0, 1:].sum() / support[0]) if support[0] else 0.0,
           "n": int(cm.sum())}
    for i, c in enumerate(classes):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"], out[f"support_{c}"] = float(prec[i]), float(rec[i]), float(f1[i]), int(support[i])
    return out
