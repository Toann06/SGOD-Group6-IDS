"""Metrics v1 calculation and 3-seed aggregation for SGOD-P2-W05-A3 (no torch dependency)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_CLASS_ORDER: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    *,
    class_order: Sequence[str] = DEFAULT_CLASS_ORDER,
    zero_division: float = 0.0,
) -> dict[str, Any]:
    """Compute per-class, macro, micro, weighted metrics, Benign FPR, per-class FNR, Attack AUC/AP."""
    if not np.isfinite(zero_division) or not (0.0 <= float(zero_division) <= 1.0):
        raise ValueError(f"zero_division must be a finite float in [0.0, 1.0], got {zero_division!r}")

    yt_raw = np.asarray(y_true)
    yp_raw = np.asarray(y_pred)
    if not np.issubdtype(yt_raw.dtype, np.integer) or yt_raw.dtype == np.bool_:
        raise TypeError(f"y_true must have integer dtype, got {yt_raw.dtype}")
    if not np.issubdtype(yp_raw.dtype, np.integer) or yp_raw.dtype == np.bool_:
        raise TypeError(f"y_pred must have integer dtype, got {yp_raw.dtype}")

    yt = yt_raw.astype(np.int64, copy=False)
    yp = yp_raw.astype(np.int64, copy=False)
    c_order = tuple(class_order)
    num_classes = len(c_order)
    if num_classes < 2 or len(set(c_order)) != num_classes:
        raise ValueError("class_order must have >= 2 unique class names.")
    if yt.ndim != 1 or yp.shape != yt.shape or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of identical shape.")
    if np.any((yt < 0) | (yt >= num_classes)) or np.any((yp < 0) | (yp >= num_classes)):
        raise ValueError("Label index out of bounds for class_order.")

    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=np.float64)
        if probs.shape != (len(yt), num_classes) or not np.isfinite(probs).all():
            raise ValueError("y_prob must be finite float array of shape (N, num_classes).")
        if np.any((probs < 0.0) | (probs > 1.0)):
            raise ValueError("y_prob values must lie within [0.0, 1.0].")
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5, rtol=0.0):
            raise ValueError("y_prob rows must sum to 1.0 within 1e-5.")
        if not np.array_equal(yp, probs.argmax(axis=1)):
            raise ValueError("y_pred does not match argmax(y_prob).")
    else:
        probs = None

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    n = len(yt)

    per_class: dict[str, dict[str, float | int]] = {}
    missing_in_true: list[str] = []
    missing_in_pred: list[str] = []
    zero_prec_classes: list[str] = []
    zero_rec_classes: list[str] = []

    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for idx, cname in enumerate(c_order):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        sup = tp + fn
        pred_cnt = tp + fp
        supports.append(sup)

        if sup == 0:
            missing_in_true.append(cname)
            zero_rec_classes.append(cname)
            rec = float(zero_division)
        else:
            rec = float(tp / sup)

        if pred_cnt == 0:
            missing_in_pred.append(cname)
            zero_prec_classes.append(cname)
            prec = float(zero_division)
        else:
            prec = float(tp / pred_cnt)

        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else float(zero_division)
        fnr = float(1.0 - rec) if sup > 0 else float(zero_division)

        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        per_class[cname] = {
            "class_id": idx,
            "support": sup,
            "predicted_count": pred_cnt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "fnr": fnr,
        }

    accuracy = float(np.trace(cm) / n)
    w = np.asarray(supports, dtype=np.float64)
    w_sum = float(w.sum())

    macro_p = float(np.mean(precs))
    macro_r = float(np.mean(recs))
    macro_f1 = float(np.mean(f1s))
    weighted_p = float(np.dot(precs, w) / w_sum) if w_sum > 0 else 0.0
    weighted_r = float(np.dot(recs, w) / w_sum) if w_sum > 0 else 0.0
    weighted_f1 = float(np.dot(f1s, w) / w_sum) if w_sum > 0 else 0.0

    normal_sup = int(cm[0].sum())
    normal_fp = int(normal_sup - cm[0, 0])
    benign_fpr = float(normal_fp / normal_sup) if normal_sup > 0 else float(zero_division)

    attack_roc_auc: float | None = None
    attack_ap: float | None = None
    if probs is not None:
        y_bin = (yt != 0).astype(np.int64)
        p_attack = np.clip(1.0 - probs[:, 0], 0.0, 1.0)
        if len(np.unique(y_bin)) == 2:
            attack_roc_auc = float(roc_auc_score(y_bin, p_attack))
            attack_ap = float(average_precision_score(y_bin, p_attack))

    out: dict[str, Any] = {
        "sample_count": n,
        "num_classes": num_classes,
        "class_order": list(c_order),
        "accuracy": accuracy,
        "precision_macro": macro_p,
        "recall_macro": macro_r,
        "f1_macro": macro_f1,
        "precision_weighted": weighted_p,
        "recall_weighted": weighted_r,
        "f1_weighted": weighted_f1,
        "f1_micro": accuracy,
        "benign_fpr": benign_fpr,
        "attack_roc_auc": attack_roc_auc,
        "attack_average_precision": attack_ap,
        "per_class": per_class,
        "zero_division_audit": {
            "policy": float(zero_division),
            "has_zero_division": bool(zero_prec_classes or zero_rec_classes),
            "missing_in_true": missing_in_true,
            "missing_in_pred": missing_in_pred,
            "zero_precision_classes": zero_prec_classes,
            "zero_recall_classes": zero_rec_classes,
        },
        "confusion_matrix": cm.tolist(),
    }
    for cname in ("dos", "fuzzy", "gear", "rpm"):
        if cname in per_class:
            out[f"fnr_{cname}"] = float(per_class[cname]["fnr"])
    return out


def aggregate_three_seeds(
    runs: Sequence[Mapping[str, Any]],
    *,
    profile: str,
    expected_seeds: Sequence[int] = (42, 43, 44),
    ddof: int = 1,
) -> dict[str, Any]:
    """Aggregate observed multi-seed metrics (mean +/- std) rejecting duplicates & mixed types."""
    by_seed: dict[int, Mapping[str, Any]] = {}
    obs_types: set[str] = set()
    for r in runs:
        if r.get("model_profile") != profile or r.get("evaluation_status") != "EVALUATED_OBSERVED":
            continue
        seed = int(r["seed"])
        if seed in by_seed:
            raise ValueError(f"DUPLICATE_SEED: profile={profile!r} has duplicate seed={seed}")
        by_seed[seed] = r
        obs_types.add(str(r.get("observation_type", "observed")))

    if len(obs_types) > 1:
        raise ValueError(f"Cannot mix observation types in 3-seed aggregation: {obs_types}")
    if obs_types and obs_types != {"observed"}:
        raise ValueError(f"Refusing to aggregate non-observed runs: {obs_types}")

    metric_keys = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "benign_fpr",
        "fnr_dos",
        "fnr_fuzzy",
        "fnr_gear",
        "fnr_rpm",
    )
    present_seeds = [s for s in expected_seeds if s in by_seed]
    n_present = len(present_seeds)
    if n_present == len(expected_seeds):
        status = f"COMPLETE ({n_present}/{len(expected_seeds)} seeds)"
    elif n_present > 0:
        status = f"PARTIAL ({n_present}/{len(expected_seeds)} seeds)"
    else:
        status = f"MISSING (0/{len(expected_seeds)} seeds)"

    obs_label = next(iter(obs_types)) if obs_types else "not_available"
    rows: list[dict[str, Any]] = []
    for mk in metric_keys:
        if present_seeds and all(mk not in by_seed[s] for s in present_seeds):
            continue
        seed_vals = [float(by_seed[s][mk]) if (s in by_seed and mk in by_seed[s]) else None for s in expected_seeds]
        valid = [v for v in seed_vals if v is not None]
        mean_val = float(np.mean(valid)) if valid else None
        std_val = float(np.std(valid, ddof=ddof)) if len(valid) >= 2 else None
        rows.append(
            {
                "metric": mk,
                "profile": profile,
                "seed_42": seed_vals[0] if len(seed_vals) > 0 else None,
                "seed_43": seed_vals[1] if len(seed_vals) > 1 else None,
                "seed_44": seed_vals[2] if len(seed_vals) > 2 else None,
                "mean": mean_val,
                "std": std_val,
                "ddof": ddof,
                "observation_type": obs_label,
                "status": status,
            }
        )

    return {
        "profile": profile,
        "expected_seeds": list(expected_seeds),
        "present_seeds": present_seeds,
        "ddof": ddof,
        "observation_type": obs_label,
        "status": status,
        "metrics": rows,
    }
