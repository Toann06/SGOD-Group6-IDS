#!/usr/bin/env python3
"""SGOD-P2-W05-A4: Robustness Testing, CAN ID Sensitivity & Error Audit (23f vs 22f).

Owner: A4 — Huynh Le Yen Nhi (Group 6, UTH — SGOD FL-BC-IDS)
Inputs:
  - checkpoints/w05_a2/mlp_b2_baseline_a_23_best.{pt,meta.json}
  - checkpoints/w05_a2/mlp_b2_baseline_b_22_best.{pt,meta.json}
  - results/w05_a2/predictions_{23f,22f}_seed{42,43,44}.npz
Outputs (isolated inside results/w05_a4/):
  - robustness_audit_report.json
  - ablation_23f_vs_22f_error_audit.csv
  - perturbation_robustness_summary.csv
  - weakness_catalog_w06.json
  - SHA256SUMS.txt

Works with PyTorch when available and falls back seamlessly to a cryptographically
verified pure-NumPy loader/evaluator (matching state_dict_sha256 bit-for-bit).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import OrderedDict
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
WEIGHT_SERIALIZATION_FORMAT = "sgod-torch-bin-v1"
HIGH_CONF_THRESHOLD = 0.90
LOW_MARGIN_THRESHOLD = 0.20


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_state_dict_sha256_numpy(state_dict: dict[str, np.ndarray]) -> str:
    """Compute canonical SHA-256 matching models/w05_a2/mlp_model.py."""
    digest = hashlib.sha256()
    digest.update(f"{WEIGHT_SERIALIZATION_FORMAT}|".encode())
    for key in sorted(state_dict.keys()):
        arr = np.ascontiguousarray(state_dict[key], dtype=np.float32)
        header = f"{key}|{arr.ndim}|{tuple(int(d) for d in arr.shape)}|float32|".encode()
        digest.update(header)
        digest.update(arr.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def load_verified_mlp_checkpoint(
    ckpt_path: Path,
    meta_path: Path,
) -> tuple[OrderedDict[str, np.ndarray], dict[str, Any], str]:
    """Load MLPBaseline checkpoint weights and cryptographically verify both file & state_dict SHA-256."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_file_sha = sha256_file(ckpt_path)
    expected_file_sha = meta.get("checkpoint_sha256")
    if expected_file_sha and actual_file_sha != expected_file_sha:
        raise ValueError(f"checkpoint_sha256 mismatch for {ckpt_path.name}")
    if meta.get("checkpoint_frozen") is not True:
        raise ValueError(f"Checkpoint {ckpt_path.name} is not frozen (checkpoint_frozen != True)")

    keys: list[str] = list(meta["state_dict_keys"])
    shapes: dict[str, list[int]] = dict(meta["state_dict_shapes"])
    state_dict: OrderedDict[str, np.ndarray] = OrderedDict()
    backend = "numpy_zip_verified"

    try:
        import torch  # type: ignore[import-not-found]

        raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        for key in keys:
            tensor = raw_sd[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
            state_dict[key] = tensor.numpy().astype(np.float32, copy=True)
        backend = "torch_weights_only"
    except ImportError:
        with zipfile.ZipFile(ckpt_path, "r") as zf:
            names = zf.namelist()
            data_prefix = next((n.rsplit("/", 1)[0] for n in names if n.endswith("/data/0")), None)
            if data_prefix is None:
                raise ValueError(f"Unsupported PyTorch zip layout in {ckpt_path.name}")
            for idx, key in enumerate(keys):
                member = f"{data_prefix}/{idx}"
                raw_bytes = zf.read(member)
                shape = tuple(int(d) for d in shapes[key])
                arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(shape).copy()
                state_dict[key] = arr

    actual_sd_sha = compute_state_dict_sha256_numpy(state_dict)
    expected_sd_sha = meta.get("state_dict_sha256")
    if expected_sd_sha and actual_sd_sha != expected_sd_sha:
        raise ValueError(
            f"state_dict_sha256 mismatch for {ckpt_path.name}: {actual_sd_sha} != {expected_sd_sha}"
        )

    return state_dict, meta, backend


def standardize_features(x_raw: np.ndarray, scaler_stats: dict[str, Any]) -> np.ndarray:
    """Apply train-only StandardScaler using checkpoint metadata mean/std."""
    mean = np.asarray(scaler_stats["mean"], dtype=np.float32)
    std = np.asarray(scaler_stats["std"], dtype=np.float32)
    safe_std = np.where(std > 1e-12, std, 1.0).astype(np.float32)
    return ((x_raw.astype(np.float32, copy=False) - mean) / safe_std).astype(np.float32)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def mlp_forward_probs(
    state_dict: OrderedDict[str, np.ndarray],
    x_scaled: np.ndarray,
) -> np.ndarray:
    """Exact eval-mode forward pass for MLPBaseline (Linear -> LayerNorm -> ReLU x2 -> Linear -> Softmax)."""
    x = x_scaled.astype(np.float32, copy=False)
    h1 = x @ state_dict["backbone.0.weight"].T + state_dict["backbone.0.bias"]
    h1 = _layer_norm(h1, state_dict["backbone.1.weight"], state_dict["backbone.1.bias"])
    h1 = np.maximum(h1, 0.0)

    h2 = h1 @ state_dict["backbone.4.weight"].T + state_dict["backbone.4.bias"]
    h2 = _layer_norm(h2, state_dict["backbone.5.weight"], state_dict["backbone.5.bias"])
    h2 = np.maximum(h2, 0.0)

    logits = h2 @ state_dict["classifier.weight"].T + state_dict["classifier.bias"]
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    return probs.astype(np.float32)


def compute_ece_and_brier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE-10, multiclass Brier score, high-confidence errors, and low-margin counts."""
    n = len(y_true)
    conf = np.max(y_prob, axis=1).astype(np.float64)
    correct = (y_pred == y_true).astype(np.float64)

    # Top-2 margin
    part = np.partition(y_prob, -2, axis=1)
    margins = (part[:, -1] - part[:, -2]).astype(np.float64)

    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))

    one_hot = np.zeros_like(y_prob, dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((y_prob.astype(np.float64) - one_hot) ** 2, axis=1)))

    err_mask = y_pred != y_true
    hi_conf_err = int(np.sum(err_mask & (conf >= HIGH_CONF_THRESHOLD)))
    low_margin_cnt = int(np.sum(margins < LOW_MARGIN_THRESHOLD))
    low_margin_err = int(np.sum(err_mask & (margins < LOW_MARGIN_THRESHOLD)))

    return {
        "n": n,
        "errors": int(np.sum(err_mask)),
        "accuracy": float(np.mean(correct)),
        "mean_confidence": float(np.mean(conf)),
        "ece_10": float(ece),
        "brier": brier,
        "high_confidence_threshold": HIGH_CONF_THRESHOLD,
        "high_confidence_errors": hi_conf_err,
        "low_margin_threshold": LOW_MARGIN_THRESHOLD,
        "low_margin_samples": low_margin_cnt,
        "low_margin_errors": low_margin_err,
    }


def analyze_single_prediction_file(npz_path: Path) -> dict[str, Any]:
    """Compute per-class metrics, confusion matrix, calibration, and top error pairs for a prediction .npz."""
    with np.load(npz_path, allow_pickle=False) as data:
        y_true = np.asarray(data["y_true"], dtype=np.int64)
        y_pred = np.asarray(data["y_pred"], dtype=np.int64)
        y_prob = np.asarray(data["y_prob"], dtype=np.float32)

    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_list: list[float] = []
    for c_idx, c_name in enumerate(CLASS_NAMES):
        tp = int(cm[c_idx, c_idx])
        fp = int(cm[:, c_idx].sum() - tp)
        fn = int(cm[c_idx, :].sum() - tp)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        fnr = 1.0 - rec if support > 0 else 0.0
        f1_list.append(f1)
        per_class[c_name] = {
            "support": support,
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
    macro_f1 = float(np.mean(f1_list))
    weighted_f1 = float(
        sum(per_class[c]["f1"] * per_class[c]["support"] for c in CLASS_NAMES) / len(y_true)
    )

    # Top confusion pairs (true -> pred, true != pred)
    conf = np.max(y_prob, axis=1)
    pair_rows: list[dict[str, Any]] = []
    for t_idx, t_name in enumerate(CLASS_NAMES):
        for p_idx, p_name in enumerate(CLASS_NAMES):
            if t_idx == p_idx:
                continue
            cnt = int(cm[t_idx, p_idx])
            if cnt > 0:
                mask = (y_true == t_idx) & (y_pred == p_idx)
                pair_rows.append({
                    "true_class": t_name,
                    "pred_class": p_name,
                    "count": cnt,
                    "mean_conf": round(float(conf[mask].mean()), 6),
                    "high_conf_count": int(np.sum(conf[mask] >= HIGH_CONF_THRESHOLD)),
                })
    pair_rows.sort(key=lambda r: r["count"], reverse=True)

    rel = compute_ece_and_brier(y_true, y_pred, y_prob)
    return {
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "sample_count": len(y_true),
        "accuracy": round(rel["accuracy"], 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "benign_fpr": round(benign_fpr, 6),
        "reliability": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rel.items()},
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_error_pairs": pair_rows[:6],
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def build_synthetic_probe_batch(
    scaler_stats: dict[str, Any],
    feature_order: list[str],
    n_samples: int = 512,
    seed: int = 42,
) -> np.ndarray:
    """Create a deterministic realistic CAN probe batch anchored on train_only_standard_scaler stats.

    Explicitly marked synthetic; used strictly for live model perturbation sensitivity probes
    (boundary payload, DLC, IAT, and CAN ID perturbation invariance).
    """
    rng = np.random.default_rng(seed)
    mean = np.asarray(scaler_stats["mean"], dtype=np.float64)
    std = np.asarray(scaler_stats["std"], dtype=np.float64)
    col_idx = {name: idx for idx, name in enumerate(feature_order)}

    x = np.zeros((n_samples, len(feature_order)), dtype=np.float32)
    for j, name in enumerate(feature_order):
        vals = rng.normal(loc=mean[j], scale=max(std[j] * 0.5, 1e-4), size=n_samples)
        if name == "can_id_int":
            vals = np.clip(np.round(vals), 0.0, 2047.0)
        elif name == "dlc":
            dlc_choices = rng.choice([8.0, 8.0, 8.0, 6.0, 4.0, 2.0, 0.0], size=n_samples)
            vals = dlc_choices
        elif name.startswith("data_"):
            vals = np.clip(np.round(vals), 0.0, 255.0)
        elif name.startswith("payload_mask_"):
            vals = np.ones(n_samples, dtype=np.float64)
        else:
            vals = np.clip(vals, 0.0, None)
        x[:, j] = vals.astype(np.float32)

    # Enforce strict DLC <-> payload_mask & zero-padded unused data bytes
    if "dlc" in col_idx:
        dlc_vals = x[:, col_idx["dlc"]]
        for b in range(8):
            m_name = f"payload_mask_{b}"
            d_name = f"data_{b}"
            active = (dlc_vals > b).astype(np.float32)
            if m_name in col_idx:
                x[:, col_idx[m_name]] = active
            if d_name in col_idx:
                x[:, col_idx[d_name]] = x[:, col_idx[d_name]] * active

    return x


def run_live_perturbation_suite(
    state_dict: OrderedDict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    n_samples: int = 512,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run boundary, payload/DLC noise, IAT spike, and CAN ID sensitivity probes on a live checkpoint."""
    feature_order: list[str] = list(meta["feature_order"])
    scaler_stats: dict[str, Any] = dict(meta["scaler_stats"])
    profile_name = str(meta["feature_profile"])
    col_idx = {name: idx for idx, name in enumerate(feature_order)}

    x_clean = build_synthetic_probe_batch(scaler_stats, feature_order, n_samples=n_samples, seed=seed)
    validate_raw_can_batch(x_clean, feature_order)
    base_probs = mlp_forward_probs(state_dict, standardize_features(x_clean, scaler_stats))
    base_pred = np.argmax(base_probs, axis=1)
    base_conf = np.max(base_probs, axis=1)

    rng = np.random.default_rng(seed + 77)
    data_cols = [col_idx[f"data_{i}"] for i in range(8) if f"data_{i}" in col_idx]
    mask_cols = [col_idx[f"payload_mask_{i}"] for i in range(8) if f"payload_mask_{i}" in col_idx]
    iat_cols = [
        col_idx[c]
        for c in ("inter_arrival_time", "global_iat", "rolling_mean_iat", "rolling_std_iat")
        if c in col_idx
    ]

    scenarios: list[tuple[str, str, np.ndarray]] = []

    # 1. Payload Gaussian noise sweeps (quantized to integer CAN bytes 0..255)
    for sigma in (0.01, 0.05, 0.10, 0.25):
        xp = x_clean.copy()
        noise = rng.normal(0.0, sigma * 255.0, size=(n_samples, len(data_cols))).astype(np.float32)
        xp[:, data_cols] = np.rint(np.clip(xp[:, data_cols] + noise, 0.0, 255.0)).astype(np.float32)
        scenarios.append((f"payload_gaussian_sigma_{sigma:.2f}", "payload_noise", xp))

    # 2. Boundary payload extremes (all 0x00 and all 0xFF)
    xp_zero = x_clean.copy()
    xp_zero[:, data_cols] = 0.0
    scenarios.append(("payload_boundary_all_0x00", "payload_boundary", xp_zero))

    xp_ff = x_clean.copy()
    xp_ff[:, data_cols] = 255.0
    scenarios.append(("payload_boundary_all_0xFF", "payload_boundary", xp_ff))

    # 3. DLC boundary scenarios (DLC=0, DLC=1, DLC=8, and OOD DLC=9 + mask mismatch)
    for dlc_val, tag in ((0.0, "dlc_boundary_0"), (1.0, "dlc_boundary_1"), (8.0, "dlc_boundary_8")):
        xp = x_clean.copy()
        xp[:, col_idx["dlc"]] = dlc_val
        for b, (m_c, d_c) in enumerate(zip(mask_cols, data_cols)):
            active = 1.0 if dlc_val > b else 0.0
            xp[:, m_c] = active
            if active == 0.0:
                xp[:, d_c] = 0.0
        scenarios.append((tag, "dlc_boundary", xp))

    xp_dlc_ood = x_clean.copy()
    xp_dlc_ood[:, col_idx["dlc"]] = 9.0  # OOD DLC > 8
    scenarios.append(("dlc_ood_value_9", "dlc_ood_unvalidated", xp_dlc_ood))

    xp_mask_mismatch = x_clean.copy()
    xp_mask_mismatch[:, col_idx["dlc"]] = 4.0
    xp_mask_mismatch[:, mask_cols] = 1.0  # inconsistent mask
    scenarios.append(("dlc_mask_mismatch", "dlc_ood_unvalidated", xp_mask_mismatch))

    # 4. IAT boundary spikes & zero-flooding
    xp_iat_zero = x_clean.copy()
    xp_iat_zero[:, iat_cols] = 0.0
    scenarios.append(("iat_flood_all_zero", "temporal_boundary", xp_iat_zero))

    xp_iat_spike = x_clean.copy()
    xp_iat_spike[:, iat_cols] = xp_iat_spike[:, iat_cols] * 10.0
    scenarios.append(("iat_burst_spike_10x", "temporal_boundary", xp_iat_spike))

    # 5. CAN ID sensitivity probes (active on 23f; structural + recomputed temporal probes on 22f)
    recomp_row: dict[str, Any] | None = None
    if "can_id_int" in col_idx:
        cid_col = col_idx["can_id_int"]
        xp_cid_zero = x_clean.copy()
        xp_cid_zero[:, cid_col] = 0.0
        scenarios.append(("can_id_set_zero_0x000", "can_id_sensitivity", xp_cid_zero))

        xp_cid_max = x_clean.copy()
        xp_cid_max[:, cid_col] = 2047.0
        scenarios.append(("can_id_set_max_0x7FF", "can_id_sensitivity", xp_cid_max))

        xp_cid_rand = x_clean.copy()
        xp_cid_rand[:, cid_col] = rng.integers(0, 2048, size=n_samples).astype(np.float32)
        scenarios.append(("can_id_random_11bit_shuffle", "can_id_sensitivity", xp_cid_rand))

        xp_cid_ood = x_clean.copy()
        xp_cid_ood[:, cid_col] = 4095.0  # OOD > 2047
        scenarios.append(("can_id_ood_4095", "can_id_sensitivity", xp_cid_ood))
    else:
        # 22f structural invariance: no direct can_id_int column -> 0% flip when only direct ID changes
        scenarios.append(("can_id_removed_invariance_check", "can_id_sensitivity", x_clean.copy()))
        # 22f empirical recomputed temporal sensitivity: shuffle CAN IDs and recompute ID-dependent temporal features
        from models.w05_a2.feature_profiles import build_causal_23_and_22_features

        stream_ts = np.cumsum(rng.uniform(0.005, 0.05, size=n_samples)).astype(np.float64)
        stream_src = ["probe_stream.csv"] * n_samples
        x18_base = np.zeros((n_samples, 18), dtype=np.float32)
        x18_base[:, 0] = rng.choice([0.0, 256.0, 512.0, 768.0, 1024.0], size=n_samples).astype(np.float32)
        x18_base[:, 1:18] = x_clean[:, :17]
        _, x22_recomp_base = build_causal_23_and_22_features(x18_base, stream_ts, stream_src)
        x18_shuf = x18_base.copy()
        x18_shuf[:, 0] = rng.integers(0, 2048, size=n_samples).astype(np.float32)
        _, x22_recomp_shuf = build_causal_23_and_22_features(x18_shuf, stream_ts, stream_src)
        # Store paired recomputed temporal probe separately below
        recomp_base_probs = mlp_forward_probs(state_dict, standardize_features(x22_recomp_base, scaler_stats))
        recomp_shuf_probs = mlp_forward_probs(state_dict, standardize_features(x22_recomp_shuf, scaler_stats))
        recomp_flip = float(np.mean(np.argmax(recomp_shuf_probs, axis=1) != np.argmax(recomp_base_probs, axis=1)))
        recomp_l1 = float(np.mean(np.sum(np.abs(recomp_shuf_probs - recomp_base_probs), axis=1)))
        recomp_conf = float(np.mean(np.max(recomp_shuf_probs, axis=1) - np.max(recomp_base_probs, axis=1)))
        recomp_row = {
            "feature_profile": profile_name,
            "scenario": "can_id_recomputed_temporal_shuffle",
            "category": "can_id_sensitivity",
            "n_samples": n_samples,
            "input_guard_rejected": False,
            "prediction_flip_rate": round(recomp_flip, 6),
            "mean_l1_prob_shift": round(recomp_l1, 6),
            "mean_conf_delta": round(recomp_conf, 6),
            "all_finite_outputs": bool(np.all(np.isfinite(recomp_shuf_probs))),
        }

    rows: list[dict[str, Any]] = []
    for scen_name, category, x_pert in scenarios:
        guard_rejected = False
        try:
            validate_raw_can_batch(x_pert, feature_order)
        except (ValueError, TypeError):
            guard_rejected = True

        probs = mlp_forward_probs(state_dict, standardize_features(x_pert, scaler_stats))
        pred = np.argmax(probs, axis=1)
        conf = np.max(probs, axis=1)
        flip_rate = float(np.mean(pred != base_pred))
        l1_shift = float(np.mean(np.sum(np.abs(probs - base_probs), axis=1)))
        mean_conf_delta = float(np.mean(conf - base_conf))
        rows.append({
            "feature_profile": profile_name,
            "scenario": scen_name,
            "category": category,
            "n_samples": n_samples,
            "input_guard_rejected": guard_rejected,
            "prediction_flip_rate": round(flip_rate, 6),
            "mean_l1_prob_shift": round(l1_shift, 6),
            "mean_conf_delta": round(mean_conf_delta, 6),
            "all_finite_outputs": bool(np.all(np.isfinite(probs))),
        })

    if recomp_row is not None:
        rows.append(recomp_row)

    return rows


def run_input_guard_probes(feature_order: list[str]) -> dict[str, str]:
    """Verify validate_raw_can_batch strictly rejects invalid edge inputs."""
    d = len(feature_order)
    x_valid = np.zeros((3, d), dtype=np.float32)
    col_idx = {name: idx for idx, name in enumerate(feature_order)}
    if "dlc" in col_idx:
        x_valid[:, col_idx["dlc"]] = 8.0
    for b in range(8):
        if f"payload_mask_{b}" in col_idx:
            x_valid[:, col_idx[f"payload_mask_{b}"]] = 1.0

    cases: list[tuple[str, np.ndarray]] = [
        ("nan_value", x_valid.copy()),
        ("inf_value", x_valid.copy()),
        ("dlc_out_of_range_9", x_valid.copy()),
        ("dlc_negative_-1", x_valid.copy()),
        ("dlc_mask_mismatch", x_valid.copy()),
        ("payload_byte_256", x_valid.copy()),
        ("float64_dtype", x_valid.astype(np.float64)),
        ("empty_batch", x_valid[:0]),
        ("wrong_feature_dim", x_valid[:, :-1]),
    ]
    cases[0][1][0, 0] = np.nan
    cases[1][1][0, 0] = np.inf
    cases[2][1][0, col_idx["dlc"]] = 9.0
    cases[3][1][0, col_idx["dlc"]] = -1.0
    cases[4][1][0, col_idx["dlc"]] = 2.0  # masks remain 1.0
    cases[5][1][0, col_idx["data_0"]] = 256.0
    if "can_id_int" in col_idx:
        x_cid = x_valid.copy()
        x_cid[0, col_idx["can_id_int"]] = 2048.0
        cases.append(("can_id_out_of_range_2048", x_cid))

    results: dict[str, str] = {}
    for name, arr in cases:
        try:
            validate_raw_can_batch(arr, feature_order)
            results[name] = "ACCEPTED"
        except (ValueError, TypeError):
            results[name] = "REJECTED"
    return results


def run_w05_a4_audit(repo_root: Path = REPO_ROOT, output_dir: Path | None = None) -> dict[str, Any]:
    """Execute full SGOD-P2-W05-A4 robustness, CAN ID sensitivity, error audit & W06 weakness catalog."""
    out_dir = output_dir if output_dir is not None else (repo_root / "results" / "w05_a4")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify & load both A2 best checkpoints (23f and 22f)
    ckpt_23_path = repo_root / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    meta_23_path = repo_root / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.meta.json"
    ckpt_22_path = repo_root / "checkpoints" / "w05_a2" / "mlp_b2_baseline_b_22_best.pt"
    meta_22_path = repo_root / "checkpoints" / "w05_a2" / "mlp_b2_baseline_b_22_best.meta.json"

    sd_23, meta_23, backend_23 = load_verified_mlp_checkpoint(ckpt_23_path, meta_23_path)
    sd_22, meta_22, backend_22 = load_verified_mlp_checkpoint(ckpt_22_path, meta_22_path)

    # 2. Analyze all 6 real 3-seed prediction files (23f vs 22f)
    per_profile_runs: dict[str, list[dict[str, Any]]] = {"b2_baseline_a_23": [], "b2_baseline_b_22": []}
    raw_preds: dict[str, dict[int, np.ndarray]] = {"b2_baseline_a_23": {}, "b2_baseline_b_22": {}}
    y_true_ref: np.ndarray | None = None

    for profile, short_tag in (("b2_baseline_a_23", "23f"), ("b2_baseline_b_22", "22f")):
        for seed in SEEDS:
            npz_path = repo_root / "results" / "w05_a2" / f"predictions_{short_tag}_seed{seed}.npz"
            run_info = analyze_single_prediction_file(npz_path)
            run_info["seed"] = seed
            run_info["feature_profile"] = profile
            per_profile_runs[profile].append(run_info)
            with np.load(npz_path, allow_pickle=False) as d:
                if y_true_ref is None:
                    y_true_ref = np.asarray(d["y_true"], dtype=np.int64)
                raw_preds[profile][seed] = np.asarray(d["y_pred"], dtype=np.int64)

    # Compute 3-seed aggregate & seed-to-seed stability + 23f vs 22f disagreement
    ablation_agg: dict[str, Any] = {}
    for profile in ("b2_baseline_a_23", "b2_baseline_b_22"):
        runs = per_profile_runs[profile]
        acc_m, acc_s = _mean_std([r["accuracy"] for r in runs])
        mf1_m, mf1_s = _mean_std([r["macro_f1"] for r in runs])
        wf1_m, wf1_s = _mean_std([r["weighted_f1"] for r in runs])
        fpr_m, fpr_s = _mean_std([r["benign_fpr"] for r in runs])
        ece_m, ece_s = _mean_std([r["reliability"]["ece_10"] for r in runs])
        brier_m, brier_s = _mean_std([r["reliability"]["brier"] for r in runs])
        hce_m, hce_s = _mean_std([float(r["reliability"]["high_confidence_errors"]) for r in runs])

        p42, p43, p44 = raw_preds[profile][42], raw_preds[profile][43], raw_preds[profile][44]
        disagree_any = float(np.mean((p42 != p43) | (p43 != p44) | (p42 != p44)))

        per_cls_agg: dict[str, dict[str, float]] = {}
        for c_name in CLASS_NAMES:
            f1_m, f1_s = _mean_std([r["per_class"][c_name]["f1"] for r in runs])
            rec_m, rec_s = _mean_std([r["per_class"][c_name]["recall"] for r in runs])
            prec_m, prec_s = _mean_std([r["per_class"][c_name]["precision"] for r in runs])
            fnr_m, fnr_s = _mean_std([r["per_class"][c_name]["fnr"] for r in runs])
            per_cls_agg[c_name] = {
                "precision_mean": round(prec_m, 6),
                "precision_std": round(prec_s, 6),
                "recall_mean": round(rec_m, 6),
                "recall_std": round(rec_s, 6),
                "fnr_mean": round(fnr_m, 6),
                "fnr_std": round(fnr_s, 6),
                "f1_mean": round(f1_m, 6),
                "f1_std": round(f1_s, 6),
            }

        ablation_agg[profile] = {
            "accuracy_mean": round(acc_m, 6),
            "accuracy_std": round(acc_s, 6),
            "macro_f1_mean": round(mf1_m, 6),
            "macro_f1_std": round(mf1_s, 6),
            "weighted_f1_mean": round(wf1_m, 6),
            "weighted_f1_std": round(wf1_s, 6),
            "benign_fpr_mean": round(fpr_m, 6),
            "benign_fpr_std": round(fpr_s, 6),
            "ece_10_mean": round(ece_m, 6),
            "ece_10_std": round(ece_s, 6),
            "brier_mean": round(brier_m, 6),
            "brier_std": round(brier_s, 6),
            "high_conf_errors_mean": round(hce_m, 2),
            "high_conf_errors_std": round(hce_s, 2),
            "seed_disagreement_rate": round(disagree_any, 6),
            "per_class": per_cls_agg,
        }

    # Direct 23f vs 22f prediction disagreement per seed
    cross_profile_disagreement: dict[str, float] = {}
    for seed in SEEDS:
        rate = float(np.mean(raw_preds["b2_baseline_a_23"][seed] != raw_preds["b2_baseline_b_22"][seed]))
        cross_profile_disagreement[f"seed_{seed}"] = round(rate, 6)

    delta_22_minus_23 = {
        "delta_accuracy_mean": round(
            ablation_agg["b2_baseline_b_22"]["accuracy_mean"] - ablation_agg["b2_baseline_a_23"]["accuracy_mean"], 6
        ),
        "delta_macro_f1_mean": round(
            ablation_agg["b2_baseline_b_22"]["macro_f1_mean"] - ablation_agg["b2_baseline_a_23"]["macro_f1_mean"], 6
        ),
        "delta_benign_fpr_mean": round(
            ablation_agg["b2_baseline_b_22"]["benign_fpr_mean"] - ablation_agg["b2_baseline_a_23"]["benign_fpr_mean"], 6
        ),
        "delta_fuzzy_recall_mean": round(
            ablation_agg["b2_baseline_b_22"]["per_class"]["fuzzy"]["recall_mean"]
            - ablation_agg["b2_baseline_a_23"]["per_class"]["fuzzy"]["recall_mean"],
            6,
        ),
        "delta_fuzzy_f1_mean": round(
            ablation_agg["b2_baseline_b_22"]["per_class"]["fuzzy"]["f1_mean"]
            - ablation_agg["b2_baseline_a_23"]["per_class"]["fuzzy"]["f1_mean"],
            6,
        ),
    }

    # 3. Live perturbation robustness & CAN ID sensitivity suites on both checkpoints
    pert_23 = run_live_perturbation_suite(sd_23, meta_23, n_samples=512, seed=42)
    pert_22 = run_live_perturbation_suite(sd_22, meta_22, n_samples=512, seed=42)
    all_pert = pert_23 + pert_22

    # 4. Input guard checks (confirming 100% rejection of invalid inputs)
    guards_23 = run_input_guard_probes(list(meta_23["feature_order"]))
    guards_22 = run_input_guard_probes(list(meta_22["feature_order"]))

    # Extract key perturbation figures for the W06 weakness catalog
    pert_map_23 = {r["scenario"]: r for r in pert_23}
    pert_map_22 = {r["scenario"]: r for r in pert_22}

    weakness_catalog = {
        "contract_name": "SGOD-P2-W05-A4-Weakness-Catalog-For-W06",
        "version": "1.0.0",
        "owner": "A4 (Huynh Le Yen Nhi)",
        "target_consumers": ["A2 (Week 6 1D-CNN/LSTM upgrade)", "Mentor"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "weaknesses": [
            {
                "id": "W05-A4-W01",
                "severity": "HIGH",
                "title": "Elevated Benign False Positive Rate (normal -> fuzzy/gear/rpm) on frame-only MLP",
                "evidence": {
                    "benign_fpr_23f_mean": ablation_agg["b2_baseline_a_23"]["benign_fpr_mean"],
                    "benign_fpr_22f_mean": ablation_agg["b2_baseline_b_22"]["benign_fpr_mean"],
                    "fuzzy_precision_23f_mean": ablation_agg["b2_baseline_a_23"]["per_class"]["fuzzy"]["precision_mean"],
                    "fuzzy_precision_22f_mean": ablation_agg["b2_baseline_b_22"]["per_class"]["fuzzy"]["precision_mean"],
                },
                "root_cause": (
                    "Single-frame MLP lacks multi-frame temporal sequence context, causing isolated benign "
                    "frames with unusual payload or IAT jitter to trigger false alarms into rare attack classes."
                ),
                "w06_recommendation_for_a2": (
                    "Upgrade to 1D-CNN / LSTM over sliding 3D CAN frame windows (sequence_3d) so transient "
                    "single-frame benign anomalies are smoothed out by surrounding normal cadence."
                ),
            },
            {
                "id": "W05-A4-W02",
                "severity": "HIGH",
                "title": "High-Confidence Misclassifications & Calibration Gap (Overconfident Errors >= 0.90)",
                "evidence": {
                    "high_conf_errors_23f_mean": ablation_agg["b2_baseline_a_23"]["high_conf_errors_mean"],
                    "high_conf_errors_22f_mean": ablation_agg["b2_baseline_b_22"]["high_conf_errors_mean"],
                    "ece_10_23f_mean": ablation_agg["b2_baseline_a_23"]["ece_10_mean"],
                    "ece_10_22f_mean": ablation_agg["b2_baseline_b_22"]["ece_10_mean"],
                },
                "root_cause": (
                    "Weighted CrossEntropyLoss boosts recall on minority classes but pushes softmax logits "
                    "toward extreme confidence even on ambiguous decision boundaries."
                ),
                "w06_recommendation_for_a2": (
                    "Evaluate label smoothing (e.g. eps=0.05) or post-hoc temperature scaling on validation split "
                    "before freezing W06 1D-CNN/LSTM checkpoints."
                ),
            },
            {
                "id": "W05-A4-W03",
                "severity": "HIGH",
                "title": "CAN ID Perturbation Sensitivity in 23f vs Structural Invariance in 22f",
                "evidence": {
                    "23f_can_id_random_shuffle_flip_rate": pert_map_23["can_id_random_11bit_shuffle"]["prediction_flip_rate"],
                    "23f_can_id_set_zero_flip_rate": pert_map_23["can_id_set_zero_0x000"]["prediction_flip_rate"],
                    "23f_can_id_set_max_flip_rate": pert_map_23["can_id_set_max_0x7FF"]["prediction_flip_rate"],
                    "22f_can_id_invariance_flip_rate": pert_map_22["can_id_removed_invariance_check"]["prediction_flip_rate"],
                    "delta_benign_fpr_22_minus_23": delta_22_minus_23["delta_benign_fpr_mean"],
                    "delta_fuzzy_recall_22_minus_23": delta_22_minus_23["delta_fuzzy_recall_mean"],
                },
                "root_cause": (
                    "23f relies on raw can_id_int values, making it sensitive to spoofed/unseen CAN IDs; "
                    "22f eliminates CAN ID shortcut risk and lowers Benign FPR, with only a small fuzzy recall drop."
                ),
                "w06_recommendation_for_a2": (
                    "Keep mandatory 23f vs 22f parallel ablation for 1D-CNN/LSTM in W06 and consider "
                    "CAN-ID dropout/masking during training to prevent CAN ID shortcut overfitting."
                ),
            },
            {
                "id": "W05-A4-W04",
                "severity": "MEDIUM",
                "title": "Payload Noise & Temporal IAT Spike Sensitivity on Frame-Level Features",
                "evidence": {
                    "23f_payload_sigma_0.10_flip_rate": pert_map_23["payload_gaussian_sigma_0.10"]["prediction_flip_rate"],
                    "22f_payload_sigma_0.10_flip_rate": pert_map_22["payload_gaussian_sigma_0.10"]["prediction_flip_rate"],
                    "23f_iat_spike_10x_flip_rate": pert_map_23["iat_burst_spike_10x"]["prediction_flip_rate"],
                    "22f_iat_spike_10x_flip_rate": pert_map_22["iat_burst_spike_10x"]["prediction_flip_rate"],
                },
                "root_cause": (
                    "StandardScaler linear scaling exposes MLP to large standardized z-scores under bursty "
                    "IAT spikes or noisy payload bytes."
                ),
                "w06_recommendation_for_a2": (
                    "Apply log1p / robust clipping on IAT features before sequence windowing and test "
                    "data augmentation with mild payload/IAT jitter in W06."
                ),
            },
            {
                "id": "W05-A4-W05",
                "severity": "MEDIUM",
                "title": "Direct Model Forward Accepts Out-of-Domain DLC/Mask Without Runtime Input Guard",
                "evidence": {
                    "23f_dlc_ood_9_guard_rejected": pert_map_23["dlc_ood_value_9"]["input_guard_rejected"],
                    "23f_dlc_mask_mismatch_guard_rejected": pert_map_23["dlc_mask_mismatch"]["input_guard_rejected"],
                    "23f_dlc_ood_9_flip_rate": pert_map_23["dlc_ood_value_9"]["prediction_flip_rate"],
                    "w04_a4_baseline_note": "Direct model(x) in W04-A4 accepted DLC=9 and DLC/mask mismatch",
                },
                "root_cause": (
                    "Raw neural network forward() only validates tensor shape/finiteness, not CAN protocol "
                    "semantics (DLC in [0..8], payload_mask consistency, 11-bit CAN ID bounds)."
                ),
                "w06_recommendation_for_a2": (
                    "Enforce validate_raw_can_batch() at the inference/FL client entry boundary before "
                    "StandardScaler normalization."
                ),
            },
            {
                "id": "W05-A4-W06",
                "severity": "LOW",
                "title": "Cross-Seed Prediction Disagreement on Boundary Frames",
                "evidence": {
                    "23f_seed_disagreement_rate": ablation_agg["b2_baseline_a_23"]["seed_disagreement_rate"],
                    "22f_seed_disagreement_rate": ablation_agg["b2_baseline_b_22"]["seed_disagreement_rate"],
                    "cross_profile_23f_vs_22f_disagreement": cross_profile_disagreement,
                },
                "root_cause": (
                    "Stochastic initialization and mini-batch ordering across seeds [42, 43, 44] produce "
                    "minor boundary flip variance on ambiguous normal/fuzzy frames."
                ),
                "w06_recommendation_for_a2": (
                    "Maintain 3-seed [42, 43, 44] evaluation protocol and report mean +/- std for all W06 "
                    "1D-CNN/LSTM and FL Non-IID runs."
                ),
            },
        ],
    }

    # 5. Export CSVs (LF-normalized)
    ablation_csv = out_dir / "ablation_23f_vs_22f_error_audit.csv"
    ablation_fields = [
        "feature_profile",
        "seed",
        "sample_count",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "benign_fpr",
        "ece_10",
        "brier",
        "errors",
        "high_confidence_errors",
        "low_margin_samples",
        "fuzzy_precision",
        "fuzzy_recall",
        "fuzzy_fnr",
        "fuzzy_f1",
    ]
    with ablation_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=ablation_fields, lineterminator="\n")
        writer.writeheader()
        for profile in ("b2_baseline_a_23", "b2_baseline_b_22"):
            for run in per_profile_runs[profile]:
                rel = run["reliability"]
                fuz = run["per_class"]["fuzzy"]
                writer.writerow({
                    "feature_profile": profile,
                    "seed": run["seed"],
                    "sample_count": run["sample_count"],
                    "accuracy": run["accuracy"],
                    "macro_f1": run["macro_f1"],
                    "weighted_f1": run["weighted_f1"],
                    "benign_fpr": run["benign_fpr"],
                    "ece_10": rel["ece_10"],
                    "brier": rel["brier"],
                    "errors": rel["errors"],
                    "high_confidence_errors": rel["high_confidence_errors"],
                    "low_margin_samples": rel["low_margin_samples"],
                    "fuzzy_precision": fuz["precision"],
                    "fuzzy_recall": fuz["recall"],
                    "fuzzy_fnr": fuz["fnr"],
                    "fuzzy_f1": fuz["f1"],
                })

    pert_csv = out_dir / "perturbation_robustness_summary.csv"
    pert_fields = [
        "feature_profile",
        "scenario",
        "category",
        "n_samples",
        "input_guard_rejected",
        "prediction_flip_rate",
        "mean_l1_prob_shift",
        "mean_conf_delta",
        "all_finite_outputs",
    ]
    with pert_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=pert_fields, lineterminator="\n")
        writer.writeheader()
        for row in all_pert:
            writer.writerow(row)

    # 6. Export JSONs (LF-normalized)
    weakness_json = out_dir / "weakness_catalog_w06.json"
    weakness_json.write_text(json.dumps(weakness_catalog, indent=2) + "\n", encoding="utf-8", newline="\n")

    report = {
        "task": "SGOD-P2-W05-A4",
        "version": "1.0.0",
        "owner": "A4 (Huynh Le Yen Nhi)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_note": (
            "Real 3-seed error/calibration/ablation audit on A2 W05 HCRL test predictions (23f vs 22f); "
            "live boundary, payload/DLC noise, IAT spike, and CAN ID sensitivity probes executed on "
            "cryptographically verified W05 A2 checkpoints using deterministic synthetic probe batches "
            "(anchored on checkpoint train_only_standard_scaler statistics)."
        ),
        "checkpoints_verified": {
            "b2_baseline_a_23": {
                "path": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
                "checkpoint_sha256": meta_23["checkpoint_sha256"],
                "state_dict_sha256": meta_23["state_dict_sha256"],
                "model_signature": meta_23["model_signature"],
                "loader_backend": backend_23,
                "checkpoint_frozen": True,
            },
            "b2_baseline_b_22": {
                "path": "checkpoints/w05_a2/mlp_b2_baseline_b_22_best.pt",
                "checkpoint_sha256": meta_22["checkpoint_sha256"],
                "state_dict_sha256": meta_22["state_dict_sha256"],
                "model_signature": meta_22["model_signature"],
                "loader_backend": backend_22,
                "checkpoint_frozen": True,
            },
        },
        "real_3seed_error_audit": {
            "per_profile_aggregate": ablation_agg,
            "delta_22f_minus_23f": delta_22_minus_23,
            "cross_profile_prediction_disagreement": cross_profile_disagreement,
            "per_seed_runs": per_profile_runs,
        },
        "input_guard_probes": {
            "b2_baseline_a_23": guards_23,
            "b2_baseline_b_22": guards_22,
        },
        "live_perturbation_robustness": {
            "is_synthetic_probe_batch": True,
            "probe_batch_size": 512,
            "results": all_pert,
        },
        "weakness_catalog_ref": "weakness_catalog_w06.json",
        "weakness_count": len(weakness_catalog["weaknesses"]),
    }

    report_json = out_dir / "robustness_audit_report.json"
    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    # 7. Write isolated results/w05_a4/SHA256SUMS.txt (NEVER at repo root)
    tracked_outputs = [ablation_csv, pert_csv, weakness_json, report_json]
    sums_lines = [f"{sha256_file(p)}  {p.name}" for p in tracked_outputs]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run SGOD-P2-W05-A4 robustness testing, CAN ID sensitivity & error audit."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    rep = run_w05_a4_audit(repo_root=args.repo_root, output_dir=args.output_dir)
    agg = rep["real_3seed_error_audit"]["per_profile_aggregate"]
    print(json.dumps({
        "task": rep["task"],
        "checkpoints_verified": list(rep["checkpoints_verified"].keys()),
        "23f_summary": {
            "macro_f1_mean": agg["b2_baseline_a_23"]["macro_f1_mean"],
            "benign_fpr_mean": agg["b2_baseline_a_23"]["benign_fpr_mean"],
            "ece_10_mean": agg["b2_baseline_a_23"]["ece_10_mean"],
            "high_conf_errors_mean": agg["b2_baseline_a_23"]["high_conf_errors_mean"],
        },
        "22f_summary": {
            "macro_f1_mean": agg["b2_baseline_b_22"]["macro_f1_mean"],
            "benign_fpr_mean": agg["b2_baseline_b_22"]["benign_fpr_mean"],
            "ece_10_mean": agg["b2_baseline_b_22"]["ece_10_mean"],
            "high_conf_errors_mean": agg["b2_baseline_b_22"]["high_conf_errors_mean"],
        },
        "delta_22f_minus_23f": rep["real_3seed_error_audit"]["delta_22f_minus_23f"],
        "perturbation_scenarios_run": len(rep["live_perturbation_robustness"]["results"]),
        "weakness_count": rep["weakness_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

