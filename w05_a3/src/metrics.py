"""SGOD-P2-W5-A3 Metrics v1 and 3-Seed Aggregation Engine."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_BINARY_CLASSES: tuple[str, ...] = ("normal", "attack")
DEFAULT_MULTICLASS_CLASSES: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")
ALLOWED_ZERO_DIVISION: tuple[Any, ...] = (0, 1, 0.0, 1.0, "warn", "raise")


class MetricsValidationError(ValueError):
    """Raised when labels, predictions, probabilities, or metric config are invalid."""


def _validate_zero_division(zero_division: float | int | str) -> float | str:
    if isinstance(zero_division, bool):
        raise MetricsValidationError("zero_division cannot be boolean; expected 0.0, 1.0, 'warn', or 'raise'.")
    if zero_division in (0, 0.0):
        return 0.0
    if zero_division in (1, 1.0):
        return 1.0
    if zero_division in ("warn", "raise"):
        return str(zero_division)
    raise MetricsValidationError(
        f"Unsupported zero_division policy: {zero_division!r}. Expected 0.0, 1.0, 'warn', or 'raise'."
    )


def _resolve_class_order(task_mode: str, class_order: Sequence[str] | None) -> tuple[str, ...]:
    if task_mode not in ("binary", "multiclass"):
        raise MetricsValidationError(f"Unsupported task_mode: {task_mode!r}; expected 'binary' or 'multiclass'.")
    if class_order is None:
        return DEFAULT_BINARY_CLASSES if task_mode == "binary" else DEFAULT_MULTICLASS_CLASSES

    resolved = tuple(str(c) for c in class_order)
    if len(resolved) < 2:
        raise MetricsValidationError(f"class_order must have at least 2 classes, got {len(resolved)}.")
    if len(set(resolved)) != len(resolved):
        raise MetricsValidationError(f"Duplicate class names in class_order: {resolved}")
    if task_mode == "binary" and len(resolved) != 2:
        raise MetricsValidationError(f"binary task_mode requires exactly 2 classes, got {len(resolved)}.")
    return resolved


def validate_integer_labels(
    values: Sequence[int] | np.ndarray,
    *,
    name: str,
    num_classes: int,
) -> np.ndarray:
    """Validate 1D non-empty integer label array within [0, num_classes - 1]."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise MetricsValidationError(f"{name} must be a 1D sequence, got ndim={arr.ndim} shape={arr.shape}.")
    if arr.size == 0:
        raise MetricsValidationError(f"{name} must not be empty.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise MetricsValidationError(f"{name} must have integer dtype, got dtype={arr.dtype}.")
    if int(arr.min()) < 0 or int(arr.max()) >= num_classes:
        raise MetricsValidationError(
            f"{name} contains out-of-range label(s) for num_classes={num_classes}: "
            f"min={int(arr.min())}, max={int(arr.max())}."
        )
    return arr.astype(np.int64, copy=False)


def validate_probabilities(
    y_prob: Sequence[Sequence[float]] | np.ndarray,
    *,
    expected_samples: int,
    num_classes: int,
    prob_tol: float = 1e-3,
) -> np.ndarray:
    """Validate 2D finite probability matrix [0, 1] whose rows sum to 1.0 within prob_tol."""
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim != 2:
        raise MetricsValidationError(f"y_prob must be 2D (N, C), got shape={arr.shape}.")
    if arr.shape != (expected_samples, num_classes):
        raise MetricsValidationError(
            f"y_prob shape mismatch: expected ({expected_samples}, {num_classes}), got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise MetricsValidationError("y_prob contains NaN or Inf values.")
    if np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):
        raise MetricsValidationError("y_prob values must be within [0, 1].")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=prob_tol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise MetricsValidationError(
            f"y_prob rows must sum to 1.0 within tol={prob_tol}, max_error={max_err:.6g}."
        )
    clipped = np.clip(arr, 0.0, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


def _divide_with_policy(
    numerator: float,
    denominator: float,
    *,
    metric_label: str,
    zero_division: float | str,
    events: list[str],
) -> float:
    if denominator > 0:
        return float(numerator / denominator)
    msg = f"Zero division encountered for {metric_label} (denominator=0)."
    events.append(msg)
    if zero_division == "raise":
        raise ZeroDivisionError(msg)
    if zero_division == "warn":
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        return 0.0
    return float(zero_division)


def compute_binary_roc_ap(
    y_binary: np.ndarray,
    attack_scores: np.ndarray,
) -> dict[str, float | None]:
    """Compute exact threshold-sweep ROC-AUC and step-wise Average Precision."""
    if y_binary.ndim != 1 or attack_scores.ndim != 1 or len(y_binary) != len(attack_scores):
        raise MetricsValidationError("y_binary and attack_scores must be equal-length 1D arrays.")
    if len(y_binary) == 0:
        raise MetricsValidationError("Empty inputs to compute_binary_roc_ap.")
    if not np.isfinite(attack_scores).all():
        raise MetricsValidationError("Non-finite attack_scores encountered.")

    positives = int(np.sum(y_binary == 1))
    negatives = int(len(y_binary) - positives)
    if positives == 0 or negatives == 0:
        return {"attack_roc_auc": None, "attack_average_precision": None}

    order = np.argsort(-attack_scores, kind="mergesort")
    sorted_scores = attack_scores[order]
    sorted_y = y_binary[order]

    # Group tied scores so ROC/AP is invariant to tie ordering.
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    prev_recall = 0.0
    roc_auc = 0.0
    avg_precision = 0.0

    idx = 0
    n = len(sorted_scores)
    while idx < n:
        score = sorted_scores[idx]
        while idx < n and sorted_scores[idx] == score:
            if sorted_y[idx] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        tpr = tp / positives
        fpr = fp / negatives
        roc_auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_tpr, prev_fpr = tpr, fpr
        precision = tp / (tp + fp)
        avg_precision += (tpr - prev_recall) * precision
        prev_recall = tpr

    return {
        "attack_roc_auc": float(roc_auc),
        "attack_average_precision": float(avg_precision),
    }


def compute_metrics_v1(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    task_mode: str = "multiclass",
    class_order: Sequence[str] | None = None,
    y_prob: Sequence[Sequence[float]] | np.ndarray | None = None,
    benign_class: int = 0,
    zero_division: float | int | str = 0.0,
    prob_tol: float = 1e-3,
) -> dict[str, Any]:
    """Compute Accuracy, per-class & averaged Precision/Recall/F1, Benign FPR, and optional ROC/AP."""
    policy = _validate_zero_division(zero_division)
    classes = _resolve_class_order(task_mode, class_order)
    num_classes = len(classes)
    if not (0 <= benign_class < num_classes):
        raise MetricsValidationError(f"benign_class={benign_class} out of range [0, {num_classes - 1}].")

    yt = validate_integer_labels(y_true, name="y_true", num_classes=num_classes)
    yp = validate_integer_labels(y_pred, name="y_pred", num_classes=num_classes)
    if yt.shape[0] != yp.shape[0]:
        raise MetricsValidationError(
            f"Sample count mismatch: len(y_true)={yt.shape[0]} != len(y_pred)={yp.shape[0]}."
        )

    probs: np.ndarray | None = None
    if y_prob is not None:
        probs = validate_probabilities(
            y_prob,
            expected_samples=yt.shape[0],
            num_classes=num_classes,
            prob_tol=prob_tol,
        )

    flat_idx = yt * num_classes + yp
    cm = np.bincount(flat_idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    total = int(yt.shape[0])

    zero_events: list[str] = []
    missing_in_true: list[str] = []
    missing_in_pred: list[str] = []
    zero_precision_classes: list[str] = []
    zero_recall_classes: list[str] = []
    per_class: list[dict[str, Any]] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls_idx, cls_name in enumerate(classes):
        tp = int(cm[cls_idx, cls_idx])
        support_pred = int(cm[:, cls_idx].sum())
        support_true = int(cm[cls_idx, :].sum())
        fp = support_pred - tp
        fn = support_true - tp
        tn = total - tp - fp - fn

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if support_true == 0:
            missing_in_true.append(cls_name)
        if support_pred == 0:
            missing_in_pred.append(cls_name)
        if tp + fp == 0:
            zero_precision_classes.append(cls_name)
        if tp + fn == 0:
            zero_recall_classes.append(cls_name)

        p = _divide_with_policy(
            tp, tp + fp, metric_label=f"precision[{cls_name}]", zero_division=policy, events=zero_events
        )
        r = _divide_with_policy(
            tp, tp + fn, metric_label=f"recall[{cls_name}]", zero_division=policy, events=zero_events
        )
        f1 = _divide_with_policy(
            2 * tp, 2 * tp + fp + fn, metric_label=f"f1[{cls_name}]", zero_division=policy, events=zero_events
        )
        fnr = None if support_true == 0 else float(fn / support_true)
        fpr_ovr = None if (fp + tn) == 0 else float(fp / (fp + tn))

        per_class.append(
            {
                "class_id": cls_idx,
                "class_name": cls_name,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "support": support_true,
                "predicted_count": support_pred,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1),
                "fnr": fnr,
                "fpr_ovr": fpr_ovr,
            }
        )

    accuracy = float(total_tp / total)
    macro_precision = float(sum(item["precision"] for item in per_class) / num_classes)
    macro_recall = float(sum(item["recall"] for item in per_class) / num_classes)
    macro_f1 = float(sum(item["f1"] for item in per_class) / num_classes)

    # Single-label multiclass/binary: total_fp == total_fn, so micro P/R/F1 equal accuracy.
    micro_precision = float(total_tp / (total_tp + total_fp))
    micro_recall = float(total_tp / (total_tp + total_fn))
    micro_f1 = float((2 * total_tp) / (2 * total_tp + total_fp + total_fn))

    weighted_precision = float(sum(item["precision"] * item["support"] for item in per_class) / total)
    weighted_recall = float(sum(item["recall"] * item["support"] for item in per_class) / total)
    weighted_f1 = float(sum(item["f1"] * item["support"] for item in per_class) / total)

    benign_support = int(cm[benign_class, :].sum())
    benign_fp = benign_support - int(cm[benign_class, benign_class])
    benign_fpr = None if benign_support == 0 else float(benign_fp / benign_support)

    auc_ap = {"attack_roc_auc": None, "attack_average_precision": None}
    if probs is not None:
        y_bin = (yt != benign_class).astype(np.int64)
        attack_scores = 1.0 - probs[:, benign_class]
        auc_ap = compute_binary_roc_ap(y_bin, attack_scores)

    for key, val in (
        ("accuracy", accuracy),
        ("macro_precision", macro_precision),
        ("macro_recall", macro_recall),
        ("macro_f1", macro_f1),
        ("micro_f1", micro_f1),
        ("weighted_precision", weighted_precision),
        ("weighted_recall", weighted_recall),
        ("weighted_f1", weighted_f1),
    ):
        if not math.isfinite(val):
            raise MetricsValidationError(f"Non-finite metric value detected for {key}: {val}")

    return {
        "task_mode": task_mode,
        "num_classes": num_classes,
        "class_order": list(classes),
        "sample_count": total,
        "zero_division_policy": policy,
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "f1_macro": macro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "f1_weighted": weighted_f1,
        "benign_fpr": benign_fpr,
        "attack_roc_auc": auc_ap["attack_roc_auc"],
        "attack_average_precision": auc_ap["attack_average_precision"],
        "missing_in_true": missing_in_true,
        "missing_in_pred": missing_in_pred,
        "zero_precision_classes": zero_precision_classes,
        "zero_recall_classes": zero_recall_classes,
        "zero_division_events": zero_events,
        "has_zero_division": len(zero_events) > 0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_three_seed_runs(
    runs: Sequence[dict[str, Any]],
    *,
    profile: str,
    expected_seeds: Sequence[int] = (42, 43, 44),
    metric_keys: Sequence[str] = ("accuracy", "precision", "recall", "f1_macro", "f1_weighted", "benign_fpr"),
    ddof: int = 1,
    require_same_protocol: bool = True,
) -> dict[str, Any]:
    """Aggregate observed multi-seed runs for a single profile without mixing datasets/protocols."""
    if ddof not in (0, 1):
        raise MetricsValidationError(f"ddof must be 0 or 1, got {ddof}")

    matching = [r for r in runs if r.get("model_profile") == profile]
    seeds = list(expected_seeds)
    if not matching:
        rows = [
            {
                "metric": m,
                "profile": profile,
                "seed_1": None,
                "seed_2": None,
                "seed_3": None,
                "mean": None,
                "std": None,
                "observation_type": "not_available",
                "status": f"MISSING (0/{len(seeds)} seeds)",
            }
            for m in metric_keys
        ]
        return {
            "profile": profile,
            "expected_seeds": seeds,
            "available_seeds": [],
            "n_available": 0,
            "ddof": ddof,
            "observation_type": "not_available",
            "status": f"MISSING (0/{len(seeds)} seeds)",
            "rows": rows,
        }

    # Refuse cross-dataset, cross-split, cross-protocol, or mixed observed/inferred pooling.
    guard_fields = ("dataset_split", "task_mode", "origin", "evaluation_protocol_id", "observation_type")
    baseline_sig = {f: matching[0].get(f) for f in guard_fields}
    for run in matching[1:]:
        for field in guard_fields:
            if require_same_protocol and run.get(field) != baseline_sig[field]:
                raise MetricsValidationError(
                    f"Cannot aggregate runs for profile={profile!r} across mismatched {field}: "
                    f"{baseline_sig[field]!r} vs {run.get(field)!r}."
                )
    if len({r.get("split_manifest_sha256") for r in matching if r.get("split_manifest_sha256") is not None}) > 1:
        raise MetricsValidationError(
            f"Cannot aggregate runs for profile={profile!r} with mismatched split_manifest_sha256."
        )

    by_seed: dict[int, dict[str, Any]] = {}
    for run in matching:
        s = int(run["seed"])
        if s in by_seed:
            raise MetricsValidationError(f"Duplicate seed={s} found for profile={profile!r}.")
        by_seed[s] = run

    available_seeds = [s for s in seeds if s in by_seed]
    n_avail = len(available_seeds)
    obs_type = str(baseline_sig["observation_type"] or "observed")
    if n_avail == 0:
        status = f"MISSING (0/{len(seeds)} seeds)"
    elif n_avail < len(seeds):
        status = f"PARTIAL ({n_avail}/{len(seeds)} seeds)"
    else:
        status = "COMPLETE"

    rows: list[dict[str, Any]] = []
    for metric in metric_keys:
        slot_vals: list[float | None] = []
        valid_vals: list[float] = []
        for s in seeds:
            run = by_seed.get(s)
            raw = None if run is None else run.get(metric)
            val = None if raw is None else float(raw)
            slot_vals.append(val)
            if val is not None:
                valid_vals.append(val)

        mean_val = float(np.mean(valid_vals)) if valid_vals else None
        if len(valid_vals) > ddof:
            std_val: float | None = float(np.std(valid_vals, ddof=ddof))
        else:
            std_val = None

        rows.append(
            {
                "metric": metric,
                "profile": profile,
                "seed_1": slot_vals[0] if len(slot_vals) > 0 else None,
                "seed_2": slot_vals[1] if len(slot_vals) > 1 else None,
                "seed_3": slot_vals[2] if len(slot_vals) > 2 else None,
                "mean": mean_val,
                "std": std_val,
                "observation_type": obs_type,
                "status": status,
            }
        )

    return {
        "profile": profile,
        "expected_seeds": seeds,
        "available_seeds": available_seeds,
        "n_available": n_avail,
        "ddof": ddof,
        "observation_type": obs_type,
        "protocol": baseline_sig,
        "status": status,
        "rows": rows,
    }
