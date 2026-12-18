"""IDS evaluation metrics, provenance stratification, coverage checks, and multi-seed aggregation (W03 A3)."""

from __future__ import annotations

import math
from typing import Any, Sequence


def safe_div(numerator: float, denominator: float) -> float | None:
    """Return numerator / denominator, or None when denominator is zero."""
    return numerator / denominator if denominator else None


def multiclass_probs_to_attack_score(
    probs: Sequence[Sequence[float]], benign_class: int = 0
) -> list[float]:
    """Convert multiclass probability vectors into binary P(Attack) = 1 - P(Benign)."""
    scores = []
    for row in probs:
        if not (0 <= benign_class < len(row)):
            raise ValueError("benign_class out of range")
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in row) or not math.isclose(
            sum(row), 1.0, abs_tol=1e-6
        ):
            raise ValueError("Invalid probability vector")
        scores.append(1.0 - float(row[benign_class]))
    return scores


def compute_roc_ap(
    y_binary: Sequence[int], y_score: Sequence[float]
) -> dict[str, float | None]:
    """Compute binary ROC-AUC and step-wise Average Precision (AP) using pure Python."""
    if len(y_binary) != len(y_score) or not y_binary:
        raise ValueError("y_binary and y_score must be non-empty and equal length")
    if any(y not in (0, 1) for y in y_binary) or any(
        not math.isfinite(s) or not 0 <= s <= 1 for s in y_score
    ):
        raise ValueError("Invalid binary labels or probability scores")

    positives = sum(1 for y in y_binary if y == 1)
    negatives = len(y_binary) - positives
    if positives == 0 or negatives == 0:
        return {"roc_auc": None, "average_precision": None}

    pairs = sorted(zip(y_score, y_binary), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    roc_auc = 0.0
    average_precision = 0.0
    prev_recall = 0.0

    idx = 0
    n = len(pairs)
    while idx < n:
        score = pairs[idx][0]
        while idx < n and pairs[idx][0] == score:
            if pairs[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        tpr = tp / positives
        fpr = fp / negatives
        roc_auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_tpr, prev_fpr = tpr, fpr
        precision = tp / (tp + fp)
        average_precision += (tpr - prev_recall) * precision
        prev_recall = tpr

    return {"roc_auc": roc_auc, "average_precision": average_precision}


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
    y_score: Sequence[float] | Sequence[Sequence[float]] | None = None,
    benign_class: int = 0,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute confusion matrix, per-class Precision/Recall/F1/FNR, macro averages, and Benign FPR."""
    if len(y_true) != len(y_pred) or not y_true or num_classes < 2:
        raise ValueError("Invalid inputs: y_true/y_pred must be non-empty, same length, C >= 2")
    if not (0 <= benign_class < num_classes):
        raise ValueError("benign_class out of range")
    if class_names is not None and len(class_names) != num_classes:
        raise ValueError("class_names length must match num_classes")

    matrix = [[0] * num_classes for _ in range(num_classes)]
    for yt, yp in zip(y_true, y_pred):
        if not (0 <= yt < num_classes and 0 <= yp < num_classes):
            raise ValueError(f"Label out of range [0, {num_classes - 1}]: ({yt}, {yp})")
        matrix[yt][yp] += 1

    total = len(y_true)
    per_class = []
    for cls_idx in range(num_classes):
        tp = matrix[cls_idx][cls_idx]
        fp = sum(row[cls_idx] for row in matrix) - tp
        fn = sum(matrix[cls_idx]) - tp
        tn = total - tp - fp - fn
        rec = safe_div(tp, tp + fn)
        per_class.append({
            "class_id": cls_idx,
            "class_name": class_names[cls_idx] if class_names is not None else str(cls_idx),
            "precision": safe_div(tp, tp + fp),
            "recall": rec,
            "fnr": None if rec is None else 1.0 - rec,
            "f1": safe_div(2 * tp, 2 * tp + fp + fn),
            "fpr_ovr": safe_div(fp, fp + tn),
            "support": tp + fn,
        })

    valid_p = [r["precision"] for r in per_class if r["precision"] is not None]
    valid_r = [r["recall"] for r in per_class if r["recall"] is not None]
    valid_f1 = [r for r in per_class if r["f1"] is not None]

    benign_total = sum(matrix[benign_class])
    benign_false_alarms = benign_total - matrix[benign_class][benign_class]
    benign_fpr = safe_div(benign_false_alarms, benign_total)

    auc_metrics: dict[str, float | None] = {"roc_auc": None, "average_precision": None}
    if y_score is not None:
        y_binary = [0 if y == benign_class else 1 for y in y_true]
        if len(y_score) != total:
            raise ValueError("Score length mismatch")
        first = y_score[0]
        if isinstance(first, (list, tuple)):
            if any(len(row) != num_classes for row in y_score):
                raise ValueError("Probability width mismatch")
            attack_scores = multiclass_probs_to_attack_score(
                y_score, benign_class=benign_class  # type: ignore[arg-type]
            )
        else:
            attack_scores = [float(s) for s in y_score]  # type: ignore[arg-type]
        auc_metrics = compute_roc_ap(y_binary, attack_scores)

    missing_classes = [i for i, r in enumerate(per_class) if r["support"] == 0]
    return {
        "num_classes": num_classes,
        "sample_count": total,
        "missing_classes": missing_classes,
        "macro_comparable": not missing_classes,
        "matrix": matrix,
        "accuracy": sum(matrix[i][i] for i in range(num_classes)) / total,
        "per_class": per_class,
        "macro_precision": safe_div(sum(valid_p), len(valid_p)),
        "macro_recall": safe_div(sum(valid_r), len(valid_r)),
        "macro_f1": None if missing_classes else safe_div(sum(r["f1"] for r in valid_f1), len(valid_f1)),
        "weighted_f1": safe_div(
            sum(r["f1"] * r["support"] for r in valid_f1),
            sum(r["support"] for r in valid_f1),
        ),
        "benign_fpr": benign_fpr,
        "attack_roc_auc": auc_metrics["roc_auc"],
        "attack_average_precision": auc_metrics["average_precision"],
    }


def compute_provenance_stratified_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    provenances: Sequence[str],
    num_classes: int,
    y_score: Sequence[float] | Sequence[Sequence[float]] | None = None,
    benign_class: int = 0,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Report overall, observed-flag-only, and inferred-normal-only metrics separately (B1/A4 DQ-07)."""
    if not (len(y_true) == len(y_pred) == len(provenances)):
        raise ValueError("y_true, y_pred, and provenances must have equal length")

    obs_idx = [i for i, p in enumerate(provenances) if p in ("observed", "observed_flag")]
    inf_idx = [i for i, p in enumerate(provenances) if p in ("inferred", "inferred_from_source")]
    unknown = sorted({p for p in provenances if p not in ("observed", "observed_flag", "inferred", "inferred_from_source")})
    if unknown:
        raise ValueError(f"Unknown label_provenance values: {unknown}")

    overall = compute_classification_metrics(
        y_true, y_pred, num_classes=num_classes, y_score=y_score, benign_class=benign_class, class_names=class_names
    )

    observed_metrics = None
    if obs_idx:
        obs_scores = [y_score[i] for i in obs_idx] if y_score is not None else None
        observed_metrics = compute_classification_metrics(
            [y_true[i] for i in obs_idx],
            [y_pred[i] for i in obs_idx],
            num_classes=num_classes,
            y_score=obs_scores,  # type: ignore[arg-type]
            benign_class=benign_class,
            class_names=class_names,
        )

    inferred_summary = None
    if inf_idx:
        inf_true = [y_true[i] for i in inf_idx]
        inf_pred = [y_pred[i] for i in inf_idx]
        if any(y != benign_class for y in inf_true):
            raise ValueError("Inferred normal_run_data.txt records must only carry benign_class")
        false_alarms = sum(1 for yp in inf_pred if yp != benign_class)
        inferred_summary = {
            "sample_count": len(inf_idx),
            "false_alarms": false_alarms,
            "inferred_normal_fpr": false_alarms / len(inf_idx),
            "note": "Excluded from attack Recall reporting per B1/A4 DQ-07.",
        }

    return {
        "overall": overall,
        "observed_only": observed_metrics,
        "inferred_normal_only": inferred_summary,
    }


def check_split_attack_coverage(
    y_split: Sequence[int],
    num_classes: int,
    benign_class: int = 0,
    min_attack_per_class: int = 10,
) -> dict[str, Any]:
    """Verify every attack class has sufficient support in an evaluation split (DQ-06)."""
    counts = {c: 0 for c in range(num_classes)}
    for y in y_split:
        if not (0 <= y < num_classes):
            raise ValueError(f"Label out of range: {y}")
        counts[y] += 1
    deficient = {
        c: counts[c]
        for c in range(num_classes)
        if c != benign_class and counts[c] < min_attack_per_class
    }
    return {
        "total_samples": len(y_split),
        "class_counts": counts,
        "min_attack_per_class": min_attack_per_class,
        "coverage_sufficient": len(deficient) == 0,
        "deficient_attack_classes": deficient,
    }


def aggregate_multi_seed_metrics(seed_results: Sequence[dict[str, Any]], keys: Sequence[str]) -> dict[str, dict[str, float | None]]:
    """Aggregate scalar metrics across multiple seeds (mean, std, min, max)."""
    if not seed_results:
        raise ValueError("seed_results must not be empty")
    summary: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = [float(r[k]) for r in seed_results if r.get(k) is not None]
        if not vals:
            summary[k] = {"mean": None, "std": None, "min": None, "max": None, "n": 0}
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        summary[k] = {
            "mean": round(mean, 6),
            "std": round(math.sqrt(var), 6),
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "n": len(vals),
        }
    return summary
