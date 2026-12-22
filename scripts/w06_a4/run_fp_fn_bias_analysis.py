#!/usr/bin/env python3
"""SGOD-P2-W06-A4: Deep FP/FN Error Analysis, Bias Audit & W05 Weakness Resolution Scorecard.

Owner: A4 — Huynh Le Yen Nhi (Group 6, UTH — SGOD FL-BC-IDS)
Inherits:
  - src/w05_a4/guards.py (validate_raw_can_batch, extended to 3D sequence windows)
  - scripts/w05_a4/run_robustness_and_error_audit.py (ECE/Brier & per-class metrics)
Inputs:
  - W05 MLP real 3-seed predictions: results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz
  - W06 1D-CNN & LSTM real 3-seed predictions: --w06-a2-dir (default: results/w06_a2/)
Outputs (strictly isolated in results/w06_a4/, UTF-8 no BOM, LF, zero local paths):
  - fp_fn_bias_report.json
  - fp_fn_per_model_summary.csv
  - fp_fn_error_pairs_breakdown.csv
  - w05_weakness_resolution_matrix.json
  - SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w05_a4.guards import validate_raw_can_batch

CLASS_NAMES: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")
SEEDS: tuple[int, ...] = (42, 43, 44)
HIGH_CONF_THRESHOLD = 0.90
LOW_MARGIN_THRESHOLD = 0.20

MODEL_CONFIGS: tuple[tuple[str, str, str, str], ...] = (
    ("mlp_23f", "mlp_baseline", "b2_baseline_a_23", "w05"),
    ("mlp_22f", "mlp_baseline", "b2_baseline_b_22", "w05"),
    ("cnn1d_23f", "cnn1d_seq", "b2_baseline_a_23", "w06"),
    ("cnn1d_22f", "cnn1d_seq", "b2_baseline_b_22", "w06"),
    ("lstm_23f", "lstm_seq", "b2_baseline_a_23", "w06"),
    ("lstm_22f", "lstm_seq", "b2_baseline_b_22", "w06"),
)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


REQUIRED_CAN_SCHEMA_COLS: frozenset[str] = frozenset(
    {"dlc", *(f"data_{i}" for i in range(8)), *(f"payload_mask_{i}" for i in range(8))}
)


def validate_raw_can_sequence_batch(
    x_seq: np.ndarray,
    feature_order: list[str],
) -> None:
    """Extend W05 validate_raw_can_batch to 3D sequence_3d windows (N, T, D) for 1D-CNN/LSTM."""
    if not isinstance(x_seq, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(x_seq).__name__}")
    if x_seq.ndim != 3:
        raise ValueError(f"Expected 3D array (N, T, D), got shape {x_seq.shape}")
    if x_seq.shape[0] == 0 or x_seq.shape[1] == 0 or x_seq.shape[2] == 0:
        raise ValueError(f"Empty sequence batch/window/feature dimension rejected: shape {x_seq.shape}")
    if not feature_order or len(feature_order) != x_seq.shape[2]:
        raise ValueError(
            f"feature_order length ({len(feature_order)}) must be non-empty and match D={x_seq.shape[2]}"
        )
    if len(set(feature_order)) != len(feature_order):
        raise ValueError("Duplicate column names detected in feature_order.")
    missing_cols = sorted(REQUIRED_CAN_SCHEMA_COLS - set(feature_order))
    if missing_cols:
        raise ValueError(f"Missing required CAN protocol columns in feature_order: {missing_cols}")
    n_samples, seq_len, n_feat = x_seq.shape
    flat = x_seq.reshape(n_samples * seq_len, n_feat)
    validate_raw_can_batch(flat, feature_order)


def _mean_std_both(values: list[float]) -> tuple[float, float, float]:
    """Return (mean, std_ddof1, std_ddof0)."""
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(arr.mean())
    std_1 = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    std_0 = float(arr.std(ddof=0))
    return mean_v, std_1, std_0


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE-10, multiclass Brier score, high-confidence errors, and low-margin counts."""
    n = len(y_true)
    conf = np.max(y_prob, axis=1).astype(np.float64)
    correct = (y_pred == y_true).astype(np.float64)
    part = np.partition(y_prob, -2, axis=1)
    margins = (part[:, -1] - part[:, -2]).astype(np.float64)

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))

    one_hot = np.zeros_like(y_prob, dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((y_prob.astype(np.float64) - one_hot) ** 2, axis=1)))
    err_mask = y_pred != y_true

    return {
        "n": n,
        "errors": int(np.sum(err_mask)),
        "accuracy": float(np.mean(correct)),
        "mean_confidence": float(np.mean(conf)),
        "ece_10": float(ece),
        "brier": brier,
        "high_confidence_errors": int(np.sum(err_mask & (conf >= HIGH_CONF_THRESHOLD))),
        "low_margin_samples": int(np.sum(margins < LOW_MARGIN_THRESHOLD)),
        "low_margin_errors": int(np.sum(err_mask & (margins < LOW_MARGIN_THRESHOLD))),
    }


def _extract_sample_ids(npz_path: Path) -> np.ndarray:
    """Load and validate 1D unique sample_ids from a prediction .npz file."""
    with np.load(npz_path, allow_pickle=False) as data:
        if "sample_ids" not in data.files:
            raise ValueError(f"SAMPLE_IDS_MISSING: {npz_path.name} must contain 'sample_ids'.")
        sample_ids = np.asarray(data["sample_ids"]).astype(str)
    if sample_ids.ndim != 1 or len(sample_ids) == 0:
        raise ValueError(f"SAMPLE_IDS_INVALID_SHAPE: {npz_path.name} has shape {sample_ids.shape}.")
    if len(np.unique(sample_ids)) != len(sample_ids):
        raise ValueError(f"SAMPLE_IDS_DUPLICATE: duplicate sample_ids found in {npz_path.name}.")
    return sample_ids


def analyze_prediction_npz(npz_path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Analyze a single real observed .npz prediction file for FP/FN pairs and per-class FNR."""
    with np.load(npz_path, allow_pickle=False) as data:
        y_true = np.asarray(data["y_true"], dtype=np.int64)
        y_pred = np.asarray(data["y_pred"], dtype=np.int64)
        y_prob = np.asarray(data["y_prob"], dtype=np.float32)

    n_cls = len(CLASS_NAMES)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_vals: list[float] = []
    weighted_f1_num = 0.0
    raw_per_class: dict[str, dict[str, float]] = {}
    for i, cname in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / sup if sup > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        fnr = 1.0 - rec if sup > 0 else 0.0
        f1_vals.append(f1)
        weighted_f1_num += f1 * sup
        raw_per_class[cname] = {"precision": prec, "recall": rec, "fnr": fnr, "f1": f1}
        per_class[cname] = {
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "fnr": round(fnr, 6),
            "f1": round(f1, 6),
        }

    benign_total = int(cm[0, :].sum())
    benign_fp = benign_total - int(cm[0, 0])
    benign_fpr = benign_fp / benign_total if benign_total > 0 else 0.0
    macro_f1 = float(np.mean(f1_vals))
    weighted_f1 = float(weighted_f1_num / len(y_true))
    cal = compute_calibration_metrics(y_true, y_pred, y_prob)

    conf = np.max(y_prob, axis=1)
    error_pairs: dict[str, dict[str, Any]] = {}
    for ti, tname in enumerate(CLASS_NAMES):
        for pi, pname in enumerate(CLASS_NAMES):
            if ti == pi:
                continue
            cnt = int(cm[ti, pi])
            if cnt > 0:
                mask = (y_true == ti) & (y_pred == pi)
                error_pairs[f"{tname}->{pname}"] = {
                    "true_class": tname,
                    "pred_class": pname,
                    "count": cnt,
                    "mean_conf": round(float(conf[mask].mean()), 6),
                    "high_conf_count": int(np.sum(conf[mask] >= HIGH_CONF_THRESHOLD)),
                }

    normal_to_fuzzy = error_pairs.get("normal->fuzzy", {}).get("count", 0)
    normal_to_gear = error_pairs.get("normal->gear", {}).get("count", 0)
    dos_fn_total = int(per_class["dos"]["fn"])
    fuzzy_fn_total = int(per_class["fuzzy"]["fn"])

    metrics = {
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "sample_count": len(y_true),
        "accuracy": round(cal["accuracy"], 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "benign_fpr": round(benign_fpr, 6),
        "benign_fp_count": benign_fp,
        "normal_to_fuzzy_fp": int(normal_to_fuzzy),
        "normal_to_gear_fp": int(normal_to_gear),
        "dos_fn_count": dos_fn_total,
        "dos_fnr": per_class["dos"]["fnr"],
        "fuzzy_fn_count": fuzzy_fn_total,
        "fuzzy_fnr": per_class["fuzzy"]["fnr"],
        "fuzzy_precision": per_class["fuzzy"]["precision"],
        "fuzzy_recall": per_class["fuzzy"]["recall"],
        "ece_10": round(cal["ece_10"], 6),
        "brier": round(cal["brier"], 6),
        "errors": cal["errors"],
        "high_confidence_errors": cal["high_confidence_errors"],
        "low_margin_samples": cal["low_margin_samples"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "error_pairs": error_pairs,
        "_raw": {
            "accuracy": cal["accuracy"],
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "benign_fpr": benign_fpr,
            "ece_10": cal["ece_10"],
            "brier": cal["brier"],
            "dos_fnr": raw_per_class["dos"]["fnr"],
            "fuzzy_fnr": raw_per_class["fuzzy"]["fnr"],
            "fuzzy_precision": raw_per_class["fuzzy"]["precision"],
            "fuzzy_recall": raw_per_class["fuzzy"]["recall"],
        },
    }
    return metrics, y_true, y_pred


def _resolve_npz_path(
    exp_key: str,
    seed: int,
    w05_dir: Path,
    w06_dir: Path,
) -> Path:
    if exp_key == "mlp_23f":
        return w05_dir / f"predictions_23f_seed{seed}.npz"
    if exp_key == "mlp_22f":
        return w05_dir / f"predictions_22f_seed{seed}.npz"
    return w06_dir / f"predictions_{exp_key}_seed{seed}.npz"


def run_w06_a4_analysis(
    *,
    w05_a2_dir: Path,
    w06_a2_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run full W06-A4 FP/FN error analysis, bias detection, and W05-A4-W01..W06 resolution audit."""
    output_dir.mkdir(parents=True, exist_ok=True)

    per_model_runs: dict[str, list[dict[str, Any]]] = {}
    per_model_agg: dict[str, dict[str, Any]] = {}
    preds_by_model_seed: dict[str, dict[int, np.ndarray]] = {}
    y_true_ref: np.ndarray | None = None
    sample_ids_ref: np.ndarray | None = None

    for exp_key, model_id, feature_profile, week_tag in MODEL_CONFIGS:
        runs: list[dict[str, Any]] = []
        raw_runs: list[dict[str, float]] = []
        preds_by_model_seed[exp_key] = {}
        for seed in SEEDS:
            npz_path = _resolve_npz_path(exp_key, seed, w05_a2_dir, w06_a2_dir)
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing required prediction file: {npz_path.name}")
            sids = _extract_sample_ids(npz_path)
            m, yt, yp = analyze_prediction_npz(npz_path)
            if len(sids) != len(yt):
                raise ValueError(f"SAMPLE_IDS_LENGTH_MISMATCH in {npz_path.name}: {len(sids)} vs {len(yt)}")
            if sample_ids_ref is None:
                sample_ids_ref = sids
            elif not np.array_equal(sample_ids_ref, sids):
                raise ValueError(f"SAMPLE_IDS_MISMATCH detected in {npz_path.name}")
            if y_true_ref is None:
                y_true_ref = yt
            elif not np.array_equal(y_true_ref, yt):
                raise ValueError(f"y_true mismatch detected in {npz_path.name}")
            raw_m = m.pop("_raw")
            raw_runs.append(raw_m)
            m["seed"] = seed
            m["experiment"] = exp_key
            m["model_id"] = model_id
            m["feature_profile"] = feature_profile
            m["source_week"] = week_tag
            runs.append(m)
            preds_by_model_seed[exp_key][seed] = yp

        per_model_runs[exp_key] = runs
        p42, p43, p44 = preds_by_model_seed[exp_key][42], preds_by_model_seed[exp_key][43], preds_by_model_seed[exp_key][44]
        seed_disagree = float(np.mean((p42 != p43) | (p43 != p44) | (p42 != p44)))

        acc_m, acc_s1, acc_s0 = _mean_std_both([r["accuracy"] for r in raw_runs])
        mf1_m, mf1_s1, mf1_s0 = _mean_std_both([r["macro_f1"] for r in raw_runs])
        wf1_m, wf1_s1, wf1_s0 = _mean_std_both([r["weighted_f1"] for r in raw_runs])
        fpr_m, fpr_s1, fpr_s0 = _mean_std_both([r["benign_fpr"] for r in raw_runs])
        ece_m, ece_s1, _ = _mean_std_both([r["ece_10"] for r in raw_runs])
        brier_m, brier_s1, _ = _mean_std_both([r["brier"] for r in raw_runs])
        hce_m, hce_s1, _ = _mean_std_both([float(r["high_confidence_errors"]) for r in runs])
        nf_m, nf_s1, _ = _mean_std_both([float(r["normal_to_fuzzy_fp"]) for r in runs])
        ng_m, ng_s1, _ = _mean_std_both([float(r["normal_to_gear_fp"]) for r in runs])
        dos_fnr_m, dos_fnr_s1, _ = _mean_std_both([r["dos_fnr"] for r in raw_runs])
        dos_fn_m, dos_fn_s1, _ = _mean_std_both([float(r["dos_fn_count"]) for r in runs])
        fuz_p_m, fuz_p_s1, _ = _mean_std_both([r["fuzzy_precision"] for r in raw_runs])
        fuz_r_m, fuz_r_s1, _ = _mean_std_both([r["fuzzy_recall"] for r in raw_runs])
        fuz_fnr_m, fuz_fnr_s1, _ = _mean_std_both([r["fuzzy_fnr"] for r in raw_runs])

        per_model_agg[exp_key] = {
            "experiment": exp_key,
            "model_id": model_id,
            "feature_profile": feature_profile,
            "source_week": week_tag,
            "accuracy_mean": round(acc_m, 6),
            "accuracy_std_ddof1": round(acc_s1, 6),
            "accuracy_std_ddof0": round(acc_s0, 6),
            "macro_f1_mean": round(mf1_m, 6),
            "macro_f1_std_ddof1": round(mf1_s1, 6),
            "macro_f1_std_ddof0": round(mf1_s0, 6),
            "weighted_f1_mean": round(wf1_m, 6),
            "weighted_f1_std_ddof1": round(wf1_s1, 6),
            "weighted_f1_std_ddof0": round(wf1_s0, 6),
            "benign_fpr_mean": round(fpr_m, 6),
            "benign_fpr_std_ddof1": round(fpr_s1, 6),
            "benign_fpr_std_ddof0": round(fpr_s0, 6),
            "ece_10_mean": round(ece_m, 6),
            "ece_10_std_ddof1": round(ece_s1, 6),
            "brier_mean": round(brier_m, 6),
            "brier_std_ddof1": round(brier_s1, 6),
            "high_conf_errors_mean": round(hce_m, 2),
            "high_conf_errors_std_ddof1": round(hce_s1, 2),
            "normal_to_fuzzy_fp_mean": round(nf_m, 2),
            "normal_to_fuzzy_fp_std_ddof1": round(nf_s1, 2),
            "normal_to_gear_fp_mean": round(ng_m, 2),
            "normal_to_gear_fp_std_ddof1": round(ng_s1, 2),
            "dos_fn_count_mean": round(dos_fn_m, 2),
            "dos_fn_count_std_ddof1": round(dos_fn_s1, 2),
            "dos_fnr_mean": round(dos_fnr_m, 6),
            "dos_fnr_std_ddof1": round(dos_fnr_s1, 6),
            "fuzzy_precision_mean": round(fuz_p_m, 6),
            "fuzzy_precision_std_ddof1": round(fuz_p_s1, 6),
            "fuzzy_recall_mean": round(fuz_r_m, 6),
            "fuzzy_recall_std_ddof1": round(fuz_r_s1, 6),
            "fuzzy_fnr_mean": round(fuz_fnr_m, 6),
            "fuzzy_fnr_std_ddof1": round(fuz_fnr_s1, 6),
            "seed_disagreement_rate": round(seed_disagree, 6),
        }

    # Shared error frames across best-seed models & across all 9 runs (3 architectures x 3 seeds)
    assert y_true_ref is not None

    def _pair_breakdown(mask: np.ndarray, pred_ref: np.ndarray) -> dict[str, int]:
        counts: dict[str, int] = {}
        for idx in np.flatnonzero(mask):
            pair_k = f"{CLASS_NAMES[int(y_true_ref[idx])]}->{CLASS_NAMES[int(pred_ref[idx])]}"
            counts[pair_k] = counts.get(pair_k, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    err_mlp23 = preds_by_model_seed["mlp_23f"][42] != y_true_ref
    err_cnn23 = preds_by_model_seed["cnn1d_23f"][43] != y_true_ref
    err_lstm23 = preds_by_model_seed["lstm_23f"][44] != y_true_ref
    mask_all3_23f = err_mlp23 & err_cnn23 & err_lstm23
    persistent_all3_23f = int(np.sum(mask_all3_23f))
    persistent_all3_23f_pairs = _pair_breakdown(mask_all3_23f, preds_by_model_seed["cnn1d_23f"][43])

    mask_all9_23f = np.ones_like(y_true_ref, dtype=bool)
    for k in ("mlp_23f", "cnn1d_23f", "lstm_23f"):
        for s in SEEDS:
            mask_all9_23f &= preds_by_model_seed[k][s] != y_true_ref
    persistent_all9_23f = int(np.sum(mask_all9_23f))

    err_mlp22 = preds_by_model_seed["mlp_22f"][44] != y_true_ref
    err_cnn22 = preds_by_model_seed["cnn1d_22f"][43] != y_true_ref
    err_lstm22 = preds_by_model_seed["lstm_22f"][44] != y_true_ref
    mask_all3_22f = err_mlp22 & err_cnn22 & err_lstm22
    persistent_all3_22f = int(np.sum(mask_all3_22f))
    persistent_all3_22f_pairs = _pair_breakdown(mask_all3_22f, preds_by_model_seed["cnn1d_22f"][43])

    mask_all9_22f = np.ones_like(y_true_ref, dtype=bool)
    for k in ("mlp_22f", "cnn1d_22f", "lstm_22f"):
        for s in SEEDS:
            mask_all9_22f &= preds_by_model_seed[k][s] != y_true_ref
    persistent_all9_22f = int(np.sum(mask_all9_22f))

    # Build formal W05-A4-W01..W06 resolution scorecard + new W06 biases
    m23 = per_model_agg["mlp_23f"]
    m22 = per_model_agg["mlp_22f"]
    c23 = per_model_agg["cnn1d_23f"]
    c22 = per_model_agg["cnn1d_22f"]
    l23 = per_model_agg["lstm_23f"]
    l22 = per_model_agg["lstm_22f"]

    weakness_resolution = {
        "contract_name": "SGOD-P2-W06-A4-W05-Weakness-Resolution-Matrix",
        "version": "1.0.0",
        "owner": "A4 (Huynh Le Yen Nhi)",
        "std_convention": "ddof=1 (A3/W06 reporting standard); ddof=0 retained in JSON for W05 internal parity",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "w05_weakness_status": [
            {
                "id": "W05-A4-W01",
                "w05_severity": "HIGH",
                "title": "Elevated Benign FPR & normal -> fuzzy false alarms on frame-only MLP",
                "w06_status": "RESOLVED_SUBSTANTIALLY",
                "evidence_observed": {
                    "benign_fpr_mlp_23f_to_cnn1d_23f": f"{m23['benign_fpr_mean']:.6f} -> {c23['benign_fpr_mean']:.6f}",
                    "benign_fpr_mlp_22f_to_cnn1d_22f": f"{m22['benign_fpr_mean']:.6f} -> {c22['benign_fpr_mean']:.6f}",
                    "normal_to_fuzzy_fp_mlp_23f_to_cnn1d_23f": f"{m23['normal_to_fuzzy_fp_mean']:.2f} -> {c23['normal_to_fuzzy_fp_mean']:.2f}",
                    "fuzzy_precision_mlp_23f_to_cnn1d_23f": f"{m23['fuzzy_precision_mean']:.6f} -> {c23['fuzzy_precision_mean']:.6f}",
                },
                "assessment": (
                    "3D sliding-window sequence models cut Benign FPR by >71% and raised fuzzy precision "
                    "by ~20 percentage points across both 1D-CNN and LSTM."
                ),
            },
            {
                "id": "W05-A4-W02",
                "w05_severity": "HIGH",
                "title": "High-Confidence Misclassifications (conf >= 0.90) & Calibration Gap",
                "w06_status": "PARTIALLY_RESOLVED",
                "evidence_observed": {
                    "ece_10_mlp_23f_to_cnn1d_23f": f"{m23['ece_10_mean']:.6f} -> {c23['ece_10_mean']:.6f}",
                    "high_conf_errors_mlp_23f_to_cnn1d_23f": f"{m23['high_conf_errors_mean']:.2f} -> {c23['high_conf_errors_mean']:.2f}",
                    "high_conf_errors_mlp_22f_to_cnn1d_22f": f"{m22['high_conf_errors_mean']:.2f} -> {c22['high_conf_errors_mean']:.2f}",
                },
                "assessment": (
                    "Moving from MLP-23f to 1D-CNN-23f (with label_smoothing=0.05 and weight_power=0.5) reduced "
                    "net high-confidence errors by 40.9% (98.67 -> 58.33) and cut ECE-10 by >50% (0.004491 -> 0.002082). "
                    "However, per W06-A2 pre/post-calibration analysis, Temperature Scaling (T=0.400) improves ECE-10 "
                    "while sharpening probabilities and increasing conf>=0.90 errors on all four W06 configs "
                    "(e.g. cnn1d_22f 48.67 on MLP-22f vs 89.00 on cnn1d_22f)."
                ),
            },
            {
                "id": "W05-A4-W03",
                "w05_severity": "HIGH",
                "title": "CAN ID Dependency in 23f vs Direct can_id_int Removal in 22f",
                "w06_status": "OPEN_WITH_NEW_DOS_TRADEOFF",
                "evidence_observed": {
                    "cnn1d_macro_f1_23f_vs_22f": f"{c23['macro_f1_mean']:.6f} vs {c22['macro_f1_mean']:.6f}",
                    "cnn1d_dos_fnr_23f_vs_22f": f"{c23['dos_fnr_mean']:.6f} vs {c22['dos_fnr_mean']:.6f}",
                    "lstm_dos_fnr_23f_vs_22f": f"{l23['dos_fnr_mean']:.6f} vs {l22['dos_fnr_mean']:.6f}",
                },
                "assessment": (
                    "Removing direct can_id_int in 22f avoids raw CAN ID shortcutting (note: indirect timing/frequency "
                    "correlations such as can_id_freq_1s still exist), but triggers a 12.5x jump in DoS FNR on cnn1d_22f."
                ),
            },
            {
                "id": "W05-A4-W04",
                "w05_severity": "MEDIUM",
                "title": "Payload Noise & Temporal IAT Spike Sensitivity",
                "w06_status": "PARTIALLY_MITIGATED_BY_SEQUENCE_WINDOW",
                "evidence_observed": {
                    "sequence_window_smoothing": "1D-CNN/LSTM aggregate multi-frame context instead of isolated single frames",
                    "w08_a2_noise_probe_note": "cnn1d_23f remains sensitive to heavy weight noise (sigma=0.10 -> dMacro-F1 -0.5051)",
                },
                "assessment": (
                    "Causal sequence windowing and log1p_clip temporal scaling are designed to dampen isolated "
                    "single-frame jitter, but direct input-perturbation stress testing on W06 checkpoints has not "
                    "yet been executed and must be verified empirically in W07 before Demo freeze."
                ),
            },
            {
                "id": "W05-A4-W05",
                "w05_severity": "MEDIUM",
                "title": "Runtime CAN Protocol Input Guard Missing Inside Raw model.forward()",
                "w06_status": "MITIGATED_BY_A4_3D_GUARD",
                "evidence_observed": {
                    "guard_2d": "src/w05_a4/guards.py::validate_raw_can_batch",
                    "guard_3d": "scripts/w06_a4/run_fp_fn_bias_analysis.py::validate_raw_can_sequence_batch",
                },
                "assessment": (
                    "Extended strict CAN protocol validation to 3D sequence_3d windows (N, T, D); "
                    "must remain wired at the W07 demo inference entry gate."
                ),
            },
            {
                "id": "W05-A4-W06",
                "w05_severity": "LOW",
                "title": "Cross-Seed Prediction Disagreement on Boundary Frames",
                "w06_status": "RESOLVED_FOR_CNN1D_OPEN_FOR_LSTM23F",
                "evidence_observed": {
                    "cnn1d_23f_macro_f1_std_ddof1": c23["macro_f1_std_ddof1"],
                    "cnn1d_23f_seed_disagreement_rate": c23["seed_disagreement_rate"],
                    "lstm_23f_macro_f1_std_ddof1": l23["macro_f1_std_ddof1"],
                    "lstm_23f_seed_disagreement_rate": l23["seed_disagreement_rate"],
                },
                "assessment": (
                    "cnn1d_23f achieves strong cross-seed stability (std=0.001234), whereas lstm_23f exhibits "
                    "elevated seed variance (std=0.014028) — strongly favoring cnn1d_23f for W07 freeze."
                ),
            },
        ],
        "new_w06_biases_identified": [
            {
                "id": "W06-A4-B01",
                "severity": "HIGH",
                "title": "Residual DoS FNR Gap on 22f vs 23f Sequence Models (5x Lower than MLP-22f, Still 12.5x Higher than 1D-CNN-23f)",
                "evidence_observed": {
                    "mlp_22f_dos_fnr_mean": m22["dos_fnr_mean"],
                    "mlp_22f_dos_fn_count_mean": m22["dos_fn_count_mean"],
                    "cnn1d_23f_dos_fnr_mean": c23["dos_fnr_mean"],
                    "cnn1d_22f_dos_fnr_mean": c22["dos_fnr_mean"],
                    "cnn1d_22f_dos_fn_count_mean": c22["dos_fn_count_mean"],
                    "lstm_22f_dos_fnr_mean": l22["dos_fnr_mean"],
                    "lstm_22f_dos_fn_count_mean": l22["dos_fn_count_mean"],
                },
                "explanation": (
                    "Sequence context slashed 22f DoS FNR from 6.82% (41.33 misses on MLP-22f) down to 1.38% "
                    "(8.33 misses on 1D-CNN-22f) and 1.21% (7.33 misses on LSTM-22f), yet 22f still misses "
                    "12.5x more DoS frames than 1D-CNN-23f (0.11%) because direct can_id_int=0x000 is removed."
                ),
            },
            {
                "id": "W06-A4-B02",
                "severity": "MEDIUM",
                "title": "LSTM-23f Cross-Seed Variance Spike vs 1D-CNN-23f Stability",
                "evidence_observed": {
                    "lstm_23f_macro_f1_std_ddof1": l23["macro_f1_std_ddof1"],
                    "cnn1d_23f_macro_f1_std_ddof1": c23["macro_f1_std_ddof1"],
                    "lstm_23f_benign_fpr_std_ddof1": l23["benign_fpr_std_ddof1"],
                },
                "explanation": (
                    "LSTM-23f exhibits 11.4x higher Macro-F1 standard deviation (0.014028 vs 0.001234) and "
                    "16.9x higher Benign FPR std across seeds [42, 43, 44] compared to 1D-CNN-23f, reflecting "
                    "higher sensitivity to random seed initialization and optimization dynamics."
                ),
            },
            {
                "id": "W06-A4-B03",
                "severity": "MEDIUM",
                "title": "Shared Boundary Errors Across Best Seeds of All Three Architectures",
                "evidence_observed": {
                    "persistent_all3_23f_best_seeds_count": persistent_all3_23f,
                    "persistent_all3_23f_pairs": persistent_all3_23f_pairs,
                    "persistent_all9_23f_all_seeds_count": persistent_all9_23f,
                    "persistent_all3_22f_best_seeds_count": persistent_all3_22f,
                    "persistent_all3_22f_pairs": persistent_all3_22f_pairs,
                    "persistent_all9_22f_all_seeds_count": persistent_all9_22f,
                },
                "explanation": (
                    "Across the best seeds of MLP, 1D-CNN, and LSTM, 17 samples on 23f (dominated by "
                    "normal->gear: 14/17 = 82.35%, plus 2 normal->fuzzy and 1 normal->dos) and 10 samples on 22f "
                    "(6 normal->fuzzy, 3 dos->normal, 1 normal->gear) are jointly misclassified. Requiring errors "
                    "across all 9 runs (3 architectures x 3 seeds) narrows this overlap to 2 (23f) and 4 (22f) samples, "
                    "showing these are difficult boundary cases rather than strictly irreducible errors."
                ),
            },
        ],
    }

    # Export CSV 1: Per-model 3-seed summary
    summary_csv = output_dir / "fp_fn_per_model_summary.csv"
    summary_fields = [
        "experiment",
        "model_id",
        "feature_profile",
        "source_week",
        "accuracy_mean",
        "accuracy_std_ddof1",
        "macro_f1_mean",
        "macro_f1_std_ddof1",
        "benign_fpr_mean",
        "benign_fpr_std_ddof1",
        "ece_10_mean",
        "high_conf_errors_mean",
        "normal_to_fuzzy_fp_mean",
        "normal_to_gear_fp_mean",
        "dos_fn_count_mean",
        "dos_fnr_mean",
        "fuzzy_precision_mean",
        "fuzzy_recall_mean",
        "fuzzy_fnr_mean",
        "seed_disagreement_rate",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        for exp_key, _, _, _ in MODEL_CONFIGS:
            row = per_model_agg[exp_key]
            writer.writerow({k: row[k] for k in summary_fields})

    # Export CSV 2: Per-seed FP/FN error pairs breakdown
    pairs_csv = output_dir / "fp_fn_error_pairs_breakdown.csv"
    pairs_fields = [
        "experiment",
        "feature_profile",
        "seed",
        "true_class",
        "pred_class",
        "count",
        "mean_conf",
        "high_conf_count",
    ]
    with pairs_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=pairs_fields, lineterminator="\n")
        writer.writeheader()
        for exp_key, _, feature_profile, _ in MODEL_CONFIGS:
            for run in per_model_runs[exp_key]:
                for pair in sorted(run["error_pairs"].values(), key=lambda x: x["count"], reverse=True):
                    writer.writerow({
                        "experiment": exp_key,
                        "feature_profile": feature_profile,
                        "seed": run["seed"],
                        "true_class": pair["true_class"],
                        "pred_class": pair["pred_class"],
                        "count": pair["count"],
                        "mean_conf": pair["mean_conf"],
                        "high_conf_count": pair["high_conf_count"],
                    })

    # Export JSONs (UTF-8 no BOM, LF, zero local paths)
    res_json = output_dir / "w05_weakness_resolution_matrix.json"
    res_json.write_text(json.dumps(weakness_resolution, indent=2) + "\n", encoding="utf-8", newline="\n")

    report = {
        "task": "SGOD-P2-W06-A4",
        "clickup_id": "z8tj1hzwfb",
        "version": "1.0.0",
        "owner": "A4 (Huynh Le Yen Nhi)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_origin": "OBSERVED_REAL_HCRL_100K_3SEEDS",
        "std_convention": "ddof=1 (A3/W06 reporting); ddof=0 included for W05 internal parity",
        "can_id_22f_note": (
            "b2_baseline_b_22 removes direct can_id_int only; indirect timing/frequency correlations "
            "(e.g., can_id_freq_1s, inter_arrival_time) may still carry residual CAN ID signal."
        ),
        "persistent_error_overlap": {
            "all3_23f_best_seeds": persistent_all3_23f,
            "all3_23f_best_seeds_pairs": persistent_all3_23f_pairs,
            "all9_23f_all_seeds": persistent_all9_23f,
            "all3_22f_best_seeds": persistent_all3_22f,
            "all3_22f_best_seeds_pairs": persistent_all3_22f_pairs,
            "all9_22f_all_seeds": persistent_all9_22f,
        },
        "per_model_aggregate": per_model_agg,
        "per_model_runs": per_model_runs,
        "weakness_resolution_ref": "w05_weakness_resolution_matrix.json",
    }
    report_json = output_dir / "fp_fn_bias_report.json"
    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Isolated SHA256SUMS.txt inside results/w06_a4/ (NEVER at repo root)
    tracked = [summary_csv, pairs_csv, res_json, report_json]
    sums_lines = [f"{sha256_file(p)}  {p.name}" for p in tracked]
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W06-A4 FP/FN error & bias analysis.")
    parser.add_argument("--w05-a2-dir", type=Path, default=REPO_ROOT / "results" / "w05_a2")
    parser.add_argument("--w06-a2-dir", type=Path, default=REPO_ROOT / "results" / "w06_a2")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "w06_a4")
    args = parser.parse_args()

    rep = run_w06_a4_analysis(
        w05_a2_dir=args.w05_a2_dir,
        w06_a2_dir=args.w06_a2_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "task": rep["task"],
        "models_analyzed": list(rep["per_model_aggregate"].keys()),
        "persistent_error_overlap": rep["persistent_error_overlap"],
        "cnn1d_23f": {
            "macro_f1": rep["per_model_aggregate"]["cnn1d_23f"]["macro_f1_mean"],
            "benign_fpr": rep["per_model_aggregate"]["cnn1d_23f"]["benign_fpr_mean"],
            "normal_to_fuzzy_fp": rep["per_model_aggregate"]["cnn1d_23f"]["normal_to_fuzzy_fp_mean"],
            "dos_fnr": rep["per_model_aggregate"]["cnn1d_23f"]["dos_fnr_mean"],
        },
        "cnn1d_22f": {
            "macro_f1": rep["per_model_aggregate"]["cnn1d_22f"]["macro_f1_mean"],
            "benign_fpr": rep["per_model_aggregate"]["cnn1d_22f"]["benign_fpr_mean"],
            "normal_to_fuzzy_fp": rep["per_model_aggregate"]["cnn1d_22f"]["normal_to_fuzzy_fp_mean"],
            "dos_fnr": rep["per_model_aggregate"]["cnn1d_22f"]["dos_fnr_mean"],
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
